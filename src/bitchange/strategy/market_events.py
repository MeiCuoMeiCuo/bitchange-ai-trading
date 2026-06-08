from __future__ import annotations

import math
from dataclasses import dataclass, replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    TradeAction,
    TradeIntent,
)


@dataclass(frozen=True)
class MarketEventSnapshot:
    symbol: str
    timestamp: float
    direction: str
    phase: str
    trap_score: float
    confirmation_score: float
    risk_multiplier: float
    late_chase_score: float
    reversal_score: float
    orderbook_against_score: float
    taker_against_score: float
    oi_weak_score: float
    crowded_score: float
    liquidation_against_score: float
    notes: list[str]


class MarketEventFilter:
    """Classify crypto-specific event structure before an entry is allowed.

    The filter is intentionally conservative. It looks for repeatable structures
    behind bad high-volatility entries: late chase at range extremes, quick
    reversal after a fast move, order-book pressure against the trade, taker
    flow fading the move, open-interest contraction, crowded one-sided
    positioning, and liquidation pressure that does not support continuation.
    """

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None,
    ) -> tuple[TradeIntent, MarketEventSnapshot | None]:
        if (
            not self.config.market_event_filter_enabled
            or intent.action == TradeAction.HOLD
        ):
            return intent, None

        snapshot = self.snapshot(intent, features, derivatives)
        if self._should_block_weak_rebound_long(intent, snapshot):
            return (
                replace(
                    intent,
                    action=TradeAction.HOLD,
                    reason=(
                        f"{intent.reason}; market event blocked weak rebound long: "
                        f"confirm={snapshot.confirmation_score:.3f}, "
                        f"late={snapshot.late_chase_score:.3f}, "
                        f"taker_against={snapshot.taker_against_score:.3f}, "
                        f"oi_weak={snapshot.oi_weak_score:.3f}, "
                        f"notes={','.join(snapshot.notes)}"
                    ),
                ),
                snapshot,
            )

        if self._should_block_trap(intent, snapshot):
            return (
                replace(
                    intent,
                    action=TradeAction.HOLD,
                    reason=(
                        f"{intent.reason}; market event blocked trap/exhaustion: "
                        f"phase={snapshot.phase}, trap={snapshot.trap_score:.3f}, "
                        f"confirm={snapshot.confirmation_score:.3f}, "
                        f"notes={','.join(snapshot.notes)}"
                    ),
                ),
                snapshot,
            )

        if self._should_block_weak_confirmation(intent, snapshot):
            return (
                replace(
                    intent,
                    action=TradeAction.HOLD,
                    reason=(
                        f"{intent.reason}; market event blocked weak continuation: "
                        f"phase={snapshot.phase}, confirm={snapshot.confirmation_score:.3f}, "
                        f"min={self.config.event_min_confirmation_score:.3f}, "
                        f"trap={snapshot.trap_score:.3f}, "
                        f"notes={','.join(snapshot.notes)}"
                    ),
                ),
                snapshot,
            )

        if snapshot.trap_score >= self.config.event_reduce_trap_score:
            return (
                replace(
                    intent,
                    risk_fraction=intent.risk_fraction * snapshot.risk_multiplier,
                    reason=(
                        f"{intent.reason}; market event reduced risk: "
                        f"phase={snapshot.phase}, trap={snapshot.trap_score:.3f}, "
                        f"confirm={snapshot.confirmation_score:.3f}, "
                        f"risk_multiplier={snapshot.risk_multiplier:.2f}, "
                        f"notes={','.join(snapshot.notes)}"
                    ),
                ),
                snapshot,
            )

        return (
            replace(
                intent,
                reason=(
                    f"{intent.reason}; market event ok: "
                    f"phase={snapshot.phase}, trap={snapshot.trap_score:.3f}, "
                    f"confirm={snapshot.confirmation_score:.3f}, "
                    f"notes={','.join(snapshot.notes)}"
                ),
            ),
            snapshot,
        )

    def snapshot(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None,
    ) -> MarketEventSnapshot:
        direction = self._direction(intent)
        direction_name = "long" if direction > 0 else "short"
        notes: list[str] = []

        late_chase_score = self._late_chase_score(direction, features)
        if late_chase_score > 0:
            notes.append("late_chase")

        reversal_score = self._reversal_score(direction, features)
        if reversal_score > 0:
            notes.append("fast_reversal")

        orderbook_against_score = self._orderbook_against_score(direction, features)
        if orderbook_against_score > 0:
            notes.append("orderbook_against")

        taker_against_score = self._taker_against_score(direction, derivatives)
        if taker_against_score > 0:
            notes.append("taker_fade")

        oi_weak_score = self._oi_weak_score(direction, features, derivatives)
        if oi_weak_score > 0:
            notes.append("oi_not_expanding")

        crowded_score = self._crowded_score(direction, derivatives)
        if crowded_score > 0:
            notes.append("crowded_positioning")

        liquidation_against_score = self._liquidation_against_score(
            direction,
            derivatives,
        )
        if liquidation_against_score > 0:
            notes.append("liquidation_against")

        trap_score = _clamp(
            late_chase_score * 0.22
            + reversal_score * 0.22
            + orderbook_against_score * 0.16
            + taker_against_score * 0.16
            + oi_weak_score * 0.13
            + crowded_score * 0.15
            + liquidation_against_score * 0.16,
            0.0,
            1.0,
        )
        confirmation_score = self._confirmation_score(direction, features, derivatives)
        risk_multiplier = self._risk_multiplier(trap_score)
        phase = self._phase(trap_score, confirmation_score)
        if phase not in notes:
            notes.append(phase)

        return MarketEventSnapshot(
            symbol=features.symbol,
            timestamp=features.timestamp,
            direction=direction_name,
            phase=phase,
            trap_score=trap_score,
            confirmation_score=confirmation_score,
            risk_multiplier=risk_multiplier,
            late_chase_score=late_chase_score,
            reversal_score=reversal_score,
            orderbook_against_score=orderbook_against_score,
            taker_against_score=taker_against_score,
            oi_weak_score=oi_weak_score,
            crowded_score=crowded_score,
            liquidation_against_score=liquidation_against_score,
            notes=notes,
        )

    def _should_block_trap(
        self,
        intent: TradeIntent,
        snapshot: MarketEventSnapshot,
    ) -> bool:
        if snapshot.trap_score < self.config.event_block_trap_score:
            return False
        return not self._strong_event_signal(intent, snapshot)

    def _should_block_weak_confirmation(
        self,
        intent: TradeIntent,
        snapshot: MarketEventSnapshot,
    ) -> bool:
        if snapshot.confirmation_score >= self.config.event_min_confirmation_score:
            return False
        if snapshot.trap_score >= self.config.event_reduce_trap_score:
            return True
        return not self._strong_event_signal(intent, snapshot)

    def _should_block_weak_rebound_long(
        self,
        intent: TradeIntent,
        snapshot: MarketEventSnapshot,
    ) -> bool:
        if intent.action != TradeAction.OPEN_LONG:
            return False
        if self._strong_event_signal(intent, snapshot):
            return False
        return (
            snapshot.taker_against_score > 0
            and snapshot.oi_weak_score >= 0.45
            and (
                snapshot.late_chase_score > 0
                or snapshot.reversal_score > 0
            )
        )

    def _strong_event_signal(
        self,
        intent: TradeIntent,
        snapshot: MarketEventSnapshot,
    ) -> bool:
        return (
            intent.opportunity_score >= self.config.event_strong_signal_score
            and snapshot.confirmation_score >= self.config.event_strong_confirmation_score
            and snapshot.trap_score < self.config.event_block_trap_score
        )

    def _late_chase_score(
        self,
        direction: float,
        features: FeatureSnapshot,
    ) -> float:
        aligned_return = features.return_10 * direction
        if aligned_return <= self.config.event_late_move_return_10:
            return 0.0

        edge_position = (
            features.range_position
            if direction > 0
            else 1.0 - features.range_position
        )
        if edge_position < 0.82:
            return 0.0

        extreme = max(
            self.config.event_extreme_move_return_10,
            self.config.event_late_move_return_10 + 1e-9,
        )
        move_score = _clamp(
            (aligned_return - self.config.event_late_move_return_10)
            / (extreme - self.config.event_late_move_return_10),
            0.0,
            1.0,
        )
        range_score = _clamp((edge_position - 0.82) / 0.18, 0.0, 1.0)
        quality_penalty = _clamp((0.68 - features.trend_quality) / 0.68, 0.0, 1.0)
        return _clamp(
            0.30 + move_score * 0.38 + range_score * 0.22 + quality_penalty * 0.10,
            0.0,
            1.0,
        )

    def _reversal_score(
        self,
        direction: float,
        features: FeatureSnapshot,
    ) -> float:
        aligned_return = features.return_10 * direction
        if aligned_return <= self.config.event_late_move_return_10 * 0.65:
            return 0.0
        fast_against = max(
            -features.return_1 * direction,
            -features.return_3 * direction * 0.65,
        )
        threshold = max(features.ewma_volatility * 1.6, 0.003)
        if fast_against <= threshold:
            return 0.0
        return _clamp(
            0.35 + (fast_against - threshold) / max(threshold * 2.5, 1e-9),
            0.0,
            1.0,
        )

    def _orderbook_against_score(
        self,
        direction: float,
        features: FeatureSnapshot,
    ) -> float:
        against = -features.order_book_imbalance * direction
        if against <= self.config.event_orderbook_opposition:
            return 0.0
        return _clamp(
            (against - self.config.event_orderbook_opposition)
            / max(1.0 - self.config.event_orderbook_opposition, 1e-9),
            0.0,
            1.0,
        )

    def _taker_against_score(
        self,
        direction: float,
        derivatives: DerivativesSnapshot | None,
    ) -> float:
        pressure = self._taker_pressure(direction, derivatives)
        if pressure is None:
            return 0.0
        threshold = self.config.event_taker_pressure_threshold
        if pressure >= -threshold:
            return 0.0
        return _clamp((-pressure - threshold) / max(threshold * 4.0, 1e-9), 0.0, 1.0)

    def _oi_weak_score(
        self,
        direction: float,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None,
    ) -> float:
        if derivatives is None or derivatives.open_interest_change_pct is None:
            return 0.0
        aligned_return = features.return_10 * direction
        if aligned_return <= self.config.event_late_move_return_10 * 0.50:
            return 0.0
        shortfall = (
            self.config.event_min_oi_change_for_continuation
            - derivatives.open_interest_change_pct
        )
        if shortfall <= 0:
            return 0.0
        return _clamp(
            0.35
            + shortfall
            / max(abs(self.config.event_min_oi_change_for_continuation) + 0.01, 1e-9),
            0.0,
            1.0,
        )

    def _crowded_score(
        self,
        direction: float,
        derivatives: DerivativesSnapshot | None,
    ) -> float:
        if derivatives is None:
            return 0.0

        funding = derivatives.funding_rate
        ratios = [
            derivatives.global_long_short_ratio,
            derivatives.top_trader_account_ratio,
            derivatives.top_trader_position_ratio,
        ]
        if direction > 0:
            ratio_score = max(
                [_clamp(((ratio or 0.0) - 1.80) / 1.20, 0.0, 1.0) for ratio in ratios],
                default=0.0,
            )
            funding_score = 0.0 if funding is None else _clamp(funding / 0.0025, 0.0, 1.0)
        else:
            ratio_score = max(
                [
                    _clamp((0.62 - (ratio or 999.0)) / 0.40, 0.0, 1.0)
                    for ratio in ratios
                ],
                default=0.0,
            )
            funding_score = (
                0.0 if funding is None else _clamp((-funding) / 0.0025, 0.0, 1.0)
            )
        if ratio_score <= 0 and funding_score <= 0:
            return 0.0
        return _clamp(ratio_score * 0.65 + funding_score * 0.35, 0.0, 1.0)

    def _liquidation_against_score(
        self,
        direction: float,
        derivatives: DerivativesSnapshot | None,
    ) -> float:
        if derivatives is None or derivatives.liquidation_imbalance is None:
            return 0.0
        aligned = derivatives.liquidation_imbalance * direction
        threshold = self.config.event_liquidation_pressure_threshold
        if aligned >= -threshold:
            return 0.0
        return _clamp((-aligned - threshold) / max(1.0 - threshold, 1e-9), 0.0, 1.0)

    def _confirmation_score(
        self,
        direction: float,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None,
    ) -> float:
        aligned_return_3 = features.return_3 * direction
        aligned_return_10 = features.return_10 * direction
        taker_pressure = self._taker_pressure(direction, derivatives)
        oi_change = None if derivatives is None else derivatives.open_interest_change_pct
        liquidation = None if derivatives is None else derivatives.liquidation_imbalance

        trend = (
            0.34 * _clamp(features.trend_strength)
            + 0.24 * _clamp(features.trend_quality)
            + 0.12 * _clamp(1.0 - features.whipsaw_score)
        )
        price = (
            0.08 * _clamp(aligned_return_3 / 0.008)
            + 0.08 * _clamp(aligned_return_10 / 0.020)
        )
        book = 0.06 * _clamp((features.order_book_imbalance * direction + 0.15) / 0.45)
        taker = (
            0.06
            if taker_pressure is None
            else 0.10 * _clamp(
                (taker_pressure + self.config.event_taker_pressure_threshold)
                / max(self.config.event_taker_pressure_threshold * 5.0, 1e-9)
            )
        )
        oi = (
            0.04
            if oi_change is None
            else 0.08 * _clamp(
                (oi_change - self.config.event_min_oi_change_for_continuation + 0.006)
                / 0.020
            )
        )
        liquidation_score = (
            0.02
            if liquidation is None
            else 0.04 * _clamp((liquidation * direction + 0.25) / 0.75)
        )
        return _clamp(trend + price + book + taker + oi + liquidation_score, 0.0, 1.0)

    def _taker_pressure(
        self,
        direction: float,
        derivatives: DerivativesSnapshot | None,
    ) -> float | None:
        if derivatives is None or derivatives.taker_buy_sell_ratio is None:
            return None
        ratio = max(derivatives.taker_buy_sell_ratio, 1e-9)
        return math.log(ratio) * direction

    def _risk_multiplier(self, trap_score: float) -> float:
        reduce_at = self.config.event_reduce_trap_score
        if trap_score < reduce_at:
            return 1.0
        block_at = max(self.config.event_block_trap_score, reduce_at + 1e-9)
        progress = _clamp((trap_score - reduce_at) / (block_at - reduce_at), 0.0, 1.0)
        return _clamp(
            1.0 - progress * (1.0 - self.config.event_min_risk_multiplier),
            self.config.event_min_risk_multiplier,
            1.0,
        )

    def _phase(self, trap_score: float, confirmation_score: float) -> str:
        if trap_score >= self.config.event_block_trap_score:
            return "trap_or_exhaustion"
        if confirmation_score < self.config.event_min_confirmation_score:
            return "thin_confirmation"
        if trap_score >= self.config.event_reduce_trap_score:
            return "dirty_momentum"
        if confirmation_score >= self.config.event_strong_confirmation_score:
            return "confirmed_continuation"
        return "normal_continuation"

    def _direction(self, intent: TradeIntent) -> float:
        if intent.action == TradeAction.OPEN_SHORT:
            return -1.0
        return 1.0


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))
