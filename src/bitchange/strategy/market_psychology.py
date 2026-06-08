from __future__ import annotations

from dataclasses import dataclass, replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, TradeAction, TradeIntent


@dataclass(frozen=True)
class MarketPsychologyContext:
    open_price: float = 0.0
    high_price: float = 0.0
    low_price: float = 0.0
    close_price: float = 0.0
    quote_volume: float = 0.0
    avg_quote_volume: float = 0.0
    recent_high: float = 0.0
    recent_low: float = 0.0
    market_breadth_score: float = 0.0
    market_return: float = 0.0


@dataclass(frozen=True)
class MarketPsychologySnapshot:
    symbol: str
    timestamp: float
    direction: str
    danger_score: float
    risk_multiplier: float
    late_chase_score: float
    wick_trap_score: float
    chop_score: float
    market_against_score: float
    market_breadth_score: float
    volume_spike: float
    notes: list[str]


class MarketPsychologyFilter:
    """K-line based proxy for crowd psychology and manipulation-like setups.

    It does not claim to infer intent. The goal is to penalize repeatable
    structures that often hurt short-horizon high-volatility trades: chasing a
    mature move, entering into wick rejection, and trading against broad risk
    appetite.
    """

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        context: MarketPsychologyContext | None = None,
    ) -> tuple[TradeIntent, MarketPsychologySnapshot | None]:
        if not self.config.market_psychology_enabled or intent.action == TradeAction.HOLD:
            return intent, None

        snapshot = self.snapshot(intent, features, context)
        if self._should_block(intent, features, snapshot):
            reason = (
                f"{intent.reason}; market psychology blocked entry: "
                f"danger={snapshot.danger_score:.3f}, "
                f"late={snapshot.late_chase_score:.3f}, "
                f"wick={snapshot.wick_trap_score:.3f}, "
                f"chop={snapshot.chop_score:.3f}, "
                f"market_against={snapshot.market_against_score:.3f}, "
                f"notes={','.join(snapshot.notes)}"
            )
            return replace(intent, action=TradeAction.HOLD, reason=reason), snapshot

        if snapshot.danger_score >= self.config.psychology_reduce_danger_score:
            risk_fraction = intent.risk_fraction * snapshot.risk_multiplier
            reason = (
                f"{intent.reason}; market psychology reduced risk: "
                f"danger={snapshot.danger_score:.3f}, "
                f"risk_multiplier={snapshot.risk_multiplier:.2f}, "
                f"notes={','.join(snapshot.notes)}"
            )
            return replace(intent, risk_fraction=risk_fraction, reason=reason), snapshot

        reason = (
            f"{intent.reason}; market psychology ok: "
            f"danger={snapshot.danger_score:.3f}, "
            f"breadth={snapshot.market_breadth_score:.3f}"
        )
        return replace(intent, reason=reason), snapshot

    def snapshot(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        context: MarketPsychologyContext | None = None,
    ) -> MarketPsychologySnapshot:
        direction = self._direction(intent)
        direction_name = "long" if direction > 0 else "short"
        notes: list[str] = []

        late_chase_score = self._late_chase_score(direction, features)
        if late_chase_score > 0:
            notes.append("late_chase")

        chop_score = self._chop_score(features)
        if chop_score > 0:
            notes.append("chop_trap")

        wick_trap_score = self._wick_trap_score(direction, context)
        if wick_trap_score > 0:
            notes.append("wick_or_stop_hunt")

        market_against_score = self._market_against_score(direction, context)
        if market_against_score > 0:
            notes.append("market_against")

        crowd_reversal_score = self._crowd_reversal_score(
            direction,
            features,
            context,
        )
        if crowd_reversal_score > 0:
            notes.append("crowd_reversal")

        danger_score = (
            late_chase_score * 0.30
            + wick_trap_score * 0.38
            + chop_score * 0.24
            + market_against_score * self.config.psychology_market_against_weight
            + crowd_reversal_score * 0.24
        )
        danger_score = min(1.0, danger_score)

        if self._clean_trend(features) and wick_trap_score < 0.35:
            danger_score *= 0.72

        risk_multiplier = self._risk_multiplier(danger_score)
        volume_spike = self._volume_spike(context)
        return MarketPsychologySnapshot(
            symbol=features.symbol,
            timestamp=features.timestamp,
            direction=direction_name,
            danger_score=danger_score,
            risk_multiplier=risk_multiplier,
            late_chase_score=late_chase_score,
            wick_trap_score=wick_trap_score,
            chop_score=chop_score,
            market_against_score=market_against_score,
            market_breadth_score=0.0 if context is None else context.market_breadth_score,
            volume_spike=volume_spike,
            notes=notes,
        )

    def _should_block(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        snapshot: MarketPsychologySnapshot,
    ) -> bool:
        if snapshot.danger_score < self.config.psychology_block_danger_score:
            return False
        if snapshot.wick_trap_score >= 0.70:
            return True
        return not self._strong_clean_signal(intent, features)

    def _strong_clean_signal(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        score = intent.opportunity_score or 0.0
        return (
            score >= self.config.psychology_strong_signal_score
            and features.trend_strength >= 0.82
            and features.trend_quality >= 0.68
            and features.whipsaw_score <= 0.34
        )

    def _late_chase_score(
        self,
        direction: float,
        features: FeatureSnapshot,
    ) -> float:
        aligned_return = features.return_10 * direction
        if aligned_return <= self.config.psychology_late_move_return_10:
            return 0.0

        edge = self.config.psychology_range_edge
        at_edge = (
            features.range_position >= edge
            if direction > 0
            else features.range_position <= 1.0 - edge
        )
        if not at_edge:
            return 0.0

        extreme = max(
            self.config.psychology_extreme_move_return_10,
            self.config.psychology_late_move_return_10 + 1e-9,
        )
        move_score = _clamp(
            (aligned_return - self.config.psychology_late_move_return_10)
            / (extreme - self.config.psychology_late_move_return_10),
            0.0,
            1.0,
        )
        if direction > 0:
            range_score = _clamp(
                (features.range_position - edge) / max(1.0 - edge, 1e-9),
                0.0,
                1.0,
            )
        else:
            range_score = _clamp(
                ((1.0 - edge) - features.range_position) / max(1.0 - edge, 1e-9),
                0.0,
                1.0,
            )
        return _clamp(0.35 + move_score * 0.40 + range_score * 0.25, 0.0, 1.0)

    def _chop_score(self, features: FeatureSnapshot) -> float:
        if features.whipsaw_score < self.config.psychology_chop_whipsaw:
            return 0.0
        if features.trend_quality > self.config.psychology_min_clean_trend_quality:
            return 0.0
        whipsaw_score = _clamp(
            (features.whipsaw_score - self.config.psychology_chop_whipsaw)
            / max(1.0 - self.config.psychology_chop_whipsaw, 1e-9),
            0.0,
            1.0,
        )
        quality_score = _clamp(
            (self.config.psychology_min_clean_trend_quality - features.trend_quality)
            / max(self.config.psychology_min_clean_trend_quality, 1e-9),
            0.0,
            1.0,
        )
        return _clamp(0.45 + whipsaw_score * 0.30 + quality_score * 0.25, 0.0, 1.0)

    def _wick_trap_score(
        self,
        direction: float,
        context: MarketPsychologyContext | None,
    ) -> float:
        if context is None:
            return 0.0
        candle_range = context.high_price - context.low_price
        if candle_range <= 0:
            return 0.0

        upper_wick = (
            context.high_price - max(context.open_price, context.close_price)
        ) / candle_range
        lower_wick = (
            min(context.open_price, context.close_price) - context.low_price
        ) / candle_range
        against_wick = upper_wick if direction > 0 else lower_wick
        wick_score = 0.0
        if against_wick >= self.config.psychology_wick_reversal_ratio:
            wick_score = _clamp(
                (
                    against_wick
                    - self.config.psychology_wick_reversal_ratio
                )
                / max(1.0 - self.config.psychology_wick_reversal_ratio, 1e-9),
                0.0,
                1.0,
            )

        volume_score = _clamp(
            (self._volume_spike(context) - 1.0)
            / max(self.config.psychology_volume_spike_multiplier - 1.0, 1e-9),
            0.0,
            1.0,
        )
        sweep_score = self._sweep_score(direction, context)

        if wick_score <= 0 and sweep_score <= 0:
            return 0.0
        return _clamp(
            wick_score * 0.55 + volume_score * 0.25 + sweep_score * 0.45,
            0.0,
            1.0,
        )

    def _sweep_score(
        self,
        direction: float,
        context: MarketPsychologyContext,
    ) -> float:
        if context.recent_high <= 0 or context.recent_low <= 0:
            return 0.0
        if direction > 0:
            swept_high = (
                context.high_price > context.recent_high
                and context.close_price < context.recent_high
            )
            if not swept_high:
                return 0.0
            return 0.75 if self._volume_spike(context) >= 1.5 else 0.50

        swept_low = (
            context.low_price < context.recent_low
            and context.close_price > context.recent_low
        )
        if not swept_low:
            return 0.0
        return 0.75 if self._volume_spike(context) >= 1.5 else 0.50

    def _market_against_score(
        self,
        direction: float,
        context: MarketPsychologyContext | None,
    ) -> float:
        if context is None:
            return 0.0
        aligned = context.market_breadth_score * direction
        if aligned >= -0.20:
            return 0.0
        return _clamp((-aligned - 0.20) / 0.80, 0.0, 1.0)

    def _crowd_reversal_score(
        self,
        direction: float,
        features: FeatureSnapshot,
        context: MarketPsychologyContext | None,
    ) -> float:
        late_chase = self._late_chase_score(direction, features)
        if late_chase <= 0:
            return 0.0
        fast_move = features.return_1 * direction
        fast_threshold = max(features.ewma_volatility * 2.0, 0.006)
        if fast_move <= fast_threshold:
            return 0.0
        if features.trend_quality >= self.config.psychology_min_clean_trend_quality:
            return 0.0
        volume_score = _clamp(self._volume_spike(context) / 2.0, 0.0, 1.0)
        return _clamp(0.45 + late_chase * 0.30 + volume_score * 0.25, 0.0, 1.0)

    def _risk_multiplier(self, danger_score: float) -> float:
        reduce_at = self.config.psychology_reduce_danger_score
        if danger_score < reduce_at:
            return 1.0
        block_at = max(self.config.psychology_block_danger_score, reduce_at + 1e-9)
        progress = _clamp((danger_score - reduce_at) / (block_at - reduce_at), 0.0, 1.0)
        return _clamp(
            1.0 - progress * (1.0 - self.config.psychology_min_risk_multiplier),
            self.config.psychology_min_risk_multiplier,
            1.0,
        )

    def _clean_trend(self, features: FeatureSnapshot) -> bool:
        return (
            features.trend_strength >= 0.78
            and features.trend_quality >= 0.66
            and features.whipsaw_score <= 0.36
        )

    def _volume_spike(self, context: MarketPsychologyContext | None) -> float:
        if (
            context is None
            or context.avg_quote_volume <= 0
            or context.quote_volume <= 0
        ):
            return 1.0
        return max(0.0, context.quote_volume / context.avg_quote_volume)

    def _direction(self, intent: TradeIntent) -> float:
        if intent.action == TradeAction.OPEN_SHORT:
            return -1.0
        return 1.0


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
