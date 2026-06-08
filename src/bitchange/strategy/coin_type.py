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


MAJOR_SYMBOLS = {
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
}

MEME_TOKENS = {
    "1000BONK",
    "1000FLOKI",
    "1000PEPE",
    "1000RATS",
    "1000SHIB",
    "BOME",
    "BONK",
    "DOGE",
    "FLOKI",
    "JELLYJELLY",
    "MEME",
    "NEIRO",
    "PEOPLE",
    "PEPE",
    "PENGU",
    "PUMP",
    "SHIB",
    "TRUMP",
    "TOSHI",
    "USELESS",
    "WIF",
}


@dataclass(frozen=True)
class CoinTypeSnapshot:
    symbol: str
    timestamp: float
    coin_type: str
    model_family: str
    strategy_family: str
    score_add: float
    risk_multiplier: float
    reward_multiplier: float
    hold_multiplier: float
    notes: list[str]


class CoinTypeRouter:
    """Routes a symbol to a dynamic crypto trading archetype."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def classify(
        self,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None = None,
    ) -> CoinTypeSnapshot:
        notes: list[str] = []
        symbol = features.symbol.upper()
        base = _base_symbol(symbol)

        thin_liquidity = (
            features.max_spread_pct >= self.config.coin_type_max_spread_for_thin_liquidity
        )
        if thin_liquidity:
            notes.append("wide_spread")

        choppy = features.whipsaw_score >= 0.66 and features.trend_quality <= 0.46
        if choppy:
            notes.append("range_chop")

        liquidation_driven = self._liquidation_driven(derivatives)
        if liquidation_driven:
            notes.append("derivatives_shock")

        meme_like = base in MEME_TOKENS
        if meme_like:
            notes.append("meme_symbol")

        new_listing_like = self._new_listing_like(features)
        if new_listing_like:
            notes.append("new_listing_like")

        clean_high_vol_trend = (
            (features.ewma_volatility >= 0.006 or abs(features.return_10) >= 0.020)
            and features.trend_strength >= 0.76
            and features.trend_quality >= 0.60
            and features.whipsaw_score <= 0.42
        )
        if clean_high_vol_trend:
            notes.append("clean_high_vol_trend")

        if thin_liquidity:
            coin_type = "thin_liquidity"
        elif choppy:
            coin_type = "range_chop"
        elif liquidation_driven:
            coin_type = "liquidation_driven"
        elif new_listing_like:
            coin_type = "new_listing"
        elif meme_like:
            coin_type = "meme_high_vol"
        elif clean_high_vol_trend:
            coin_type = "trend_high_vol"
        elif symbol in MAJOR_SYMBOLS:
            coin_type = "major"
        else:
            coin_type = "large_alt"

        return self._snapshot_for_type(features, coin_type, notes)

    def _snapshot_for_type(
        self,
        features: FeatureSnapshot,
        coin_type: str,
        notes: list[str],
    ) -> CoinTypeSnapshot:
        if coin_type == "major":
            return CoinTypeSnapshot(
                symbol=features.symbol,
                timestamp=features.timestamp,
                coin_type=coin_type,
                model_family="beta_trend",
                strategy_family="lower_beta_trend_follow",
                score_add=0.0,
                risk_multiplier=self.config.coin_type_major_risk_multiplier,
                reward_multiplier=0.85,
                hold_multiplier=1.20,
                notes=notes,
            )
        if coin_type == "meme_high_vol":
            return CoinTypeSnapshot(
                symbol=features.symbol,
                timestamp=features.timestamp,
                coin_type=coin_type,
                model_family="orderflow_momentum",
                strategy_family="fast_partial_momentum",
                score_add=self.config.coin_type_meme_score_add,
                risk_multiplier=self.config.coin_type_meme_risk_multiplier,
                reward_multiplier=1.18,
                hold_multiplier=0.72,
                notes=notes,
            )
        if coin_type == "liquidation_driven":
            return CoinTypeSnapshot(
                symbol=features.symbol,
                timestamp=features.timestamp,
                coin_type=coin_type,
                model_family="liquidation_continuation",
                strategy_family="shock_follow_with_fast_deleveraging",
                score_add=self.config.coin_type_liquidation_score_add,
                risk_multiplier=self.config.coin_type_liquidation_risk_multiplier,
                reward_multiplier=1.35,
                hold_multiplier=0.82,
                notes=notes,
            )
        if coin_type == "trend_high_vol":
            return CoinTypeSnapshot(
                symbol=features.symbol,
                timestamp=features.timestamp,
                coin_type=coin_type,
                model_family="high_vol_trend",
                strategy_family="runner_with_partials",
                score_add=0.0,
                risk_multiplier=self.config.coin_type_trend_high_vol_risk_multiplier,
                reward_multiplier=1.25,
                hold_multiplier=1.15,
                notes=notes,
            )
        if coin_type == "range_chop":
            return CoinTypeSnapshot(
                symbol=features.symbol,
                timestamp=features.timestamp,
                coin_type=coin_type,
                model_family="chop_avoidance",
                strategy_family="no_trend_chase",
                score_add=self.config.coin_type_chop_score_add,
                risk_multiplier=self.config.coin_type_chop_risk_multiplier,
                reward_multiplier=0.70,
                hold_multiplier=0.50,
                notes=notes,
            )
        if coin_type == "thin_liquidity":
            return CoinTypeSnapshot(
                symbol=features.symbol,
                timestamp=features.timestamp,
                coin_type=coin_type,
                model_family="liquidity_guard",
                strategy_family="mostly_disabled",
                score_add=self.config.coin_type_thin_liquidity_score_add,
                risk_multiplier=self.config.coin_type_thin_liquidity_risk_multiplier,
                reward_multiplier=0.60,
                hold_multiplier=0.45,
                notes=notes,
            )
        if coin_type == "new_listing":
            return CoinTypeSnapshot(
                symbol=features.symbol,
                timestamp=features.timestamp,
                coin_type=coin_type,
                model_family="listing_lifecycle",
                strategy_family="small_size_fast_partial",
                score_add=self.config.coin_type_new_listing_score_add,
                risk_multiplier=0.35,
                reward_multiplier=1.10,
                hold_multiplier=0.55,
                notes=notes,
            )
        return CoinTypeSnapshot(
            symbol=features.symbol,
            timestamp=features.timestamp,
            coin_type="large_alt",
            model_family="relative_strength_trend",
            strategy_family="beta_adjusted_trend_follow",
            score_add=1.5,
            risk_multiplier=self.config.coin_type_large_alt_risk_multiplier,
            reward_multiplier=1.00,
            hold_multiplier=1.00,
            notes=notes,
        )

    def _liquidation_driven(
        self,
        derivatives: DerivativesSnapshot | None,
    ) -> bool:
        if derivatives is None:
            return False
        liquidation = abs(derivatives.liquidation_imbalance or 0.0)
        oi_change = abs(derivatives.open_interest_change_pct or 0.0)
        taker = derivatives.taker_buy_sell_ratio
        taker_pressure = 0.0 if taker is None else abs(math.log(max(taker, 1e-9)))
        funding = abs(derivatives.funding_rate or 0.0)
        return (
            liquidation >= 0.45
            or (oi_change >= 0.018 and taker_pressure >= 0.13)
            or (funding >= 0.003 and taker_pressure >= 0.10)
        )

    def _new_listing_like(self, features: FeatureSnapshot) -> bool:
        raw = features.raw or {}
        listing_age_days = raw.get("listing_age_days")
        if listing_age_days is not None:
            try:
                return float(listing_age_days) <= 45.0
            except (TypeError, ValueError):
                return False
        return False


class CoinTypeStrategyAdapter:
    """Applies type-specific strategy and sizing rules after scoring."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self.router = CoinTypeRouter(config)

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None,
        snapshot: CoinTypeSnapshot | None = None,
    ) -> tuple[TradeIntent, CoinTypeSnapshot | None]:
        if not self.config.coin_type_routing_enabled or intent.action == TradeAction.HOLD:
            return intent, snapshot

        snapshot = snapshot or self.router.classify(features, derivatives)
        direction = _direction(intent)
        disabled_types = {name.strip().lower() for name in self.config.coin_type_disabled_types}
        if snapshot.coin_type.lower() in disabled_types:
            return (
                replace(
                    intent,
                    action=TradeAction.HOLD,
                    reason=(
                        f"{intent.reason}; coin_type={snapshot.coin_type}; "
                        f"model={snapshot.model_family}; blocked=coin type disabled "
                        "after validation; "
                        f"notes={','.join(snapshot.notes)}"
                    ),
                ),
                snapshot,
            )

        required_score = (
            self.config.min_opportunity_score
            + snapshot.score_add
            + self._directional_score_add(snapshot, direction)
        )
        scalp_override = self._has_scalp_override(
            intent,
            features,
            snapshot,
            direction,
        )
        if (
            self.config.opportunity_scoring_enabled
            and required_score > 0
            and intent.opportunity_score < required_score
            and not scalp_override
        ):
            return (
                replace(
                    intent,
                    action=TradeAction.HOLD,
                    reason=(
                        "Coin-type gate blocked entry "
                        f"(type={snapshot.coin_type}, model={snapshot.model_family}, "
                        f"score={intent.opportunity_score:.1f}, "
                        f"required={required_score:.1f}, notes={','.join(snapshot.notes)})."
                    ),
                ),
                snapshot,
            )

        block_reason = self._block_reason(intent, features, derivatives, snapshot, direction)
        if block_reason:
            return (
                replace(
                    intent,
                    action=TradeAction.HOLD,
                    reason=(
                        f"{intent.reason}; coin_type={snapshot.coin_type}; "
                        f"model={snapshot.model_family}; blocked={block_reason}; "
                        f"notes={','.join(snapshot.notes)}"
                    ),
                ),
                snapshot,
            )

        adjusted = replace(
            intent,
            risk_fraction=intent.risk_fraction * snapshot.risk_multiplier,
            take_profit_pct=intent.take_profit_pct * snapshot.reward_multiplier,
            max_hold_seconds=max(60, int(intent.max_hold_seconds * snapshot.hold_multiplier)),
            reason=(
                f"{intent.reason}; coin_type={snapshot.coin_type}; "
                f"model={snapshot.model_family}; strategy={snapshot.strategy_family}; "
                f"type_risk={snapshot.risk_multiplier:.2f}; "
                f"type_reward={snapshot.reward_multiplier:.2f}; "
                f"type_hold={snapshot.hold_multiplier:.2f}; "
                f"notes={','.join(snapshot.notes)}"
            ),
        )
        adjusted = self._type_specific_exits(adjusted, snapshot)
        return adjusted, snapshot

    def _directional_score_add(
        self,
        snapshot: CoinTypeSnapshot,
        direction: float,
    ) -> float:
        if (
            direction < 0
            and snapshot.coin_type == "large_alt"
            and self.config.coin_type_large_alt_short_score_add > 0
        ):
            return self.config.coin_type_large_alt_short_score_add
        return 0.0

    def _block_reason(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None,
        snapshot: CoinTypeSnapshot,
        direction: float,
    ) -> str:
        strong = intent.opportunity_score >= self.config.coin_type_strong_signal_score
        aligned_return = features.return_10 * direction
        edge_position = features.range_position if direction > 0 else 1.0 - features.range_position

        if snapshot.coin_type == "thin_liquidity" and not strong:
            return f"thin liquidity requires strong signal (spread={features.max_spread_pct:.4f})"

        if snapshot.coin_type == "range_chop" and not strong:
            return (
                "range/chop type blocks trend chase "
                f"(whipsaw={features.whipsaw_score:.3f}, quality={features.trend_quality:.3f})"
            )

        if snapshot.coin_type in {"meme_high_vol", "new_listing"}:
            if (
                aligned_return >= self.config.coin_type_meme_late_chase_return
                and edge_position >= 0.88
                and features.trend_quality < 0.58
                and not strong
            ):
                return (
                    "late meme/listing chase lacks clean trend "
                    f"(aligned_return_10={aligned_return:.4f}, "
                    f"range_edge={edge_position:.3f})"
                )

        if snapshot.coin_type == "liquidation_driven":
            liquidation = 0.0 if derivatives is None else derivatives.liquidation_imbalance or 0.0
            oi_change = 0.0 if derivatives is None else derivatives.open_interest_change_pct or 0.0
            taker = None if derivatives is None else derivatives.taker_buy_sell_ratio
            taker_pressure = 0.0 if taker is None else math.log(max(taker, 1e-9)) * direction
            aligned_return_3 = features.return_3 * direction
            if self._has_scalp_override(intent, features, snapshot, direction):
                return ""
            if liquidation * direction < -0.20 and taker_pressure < -0.04 and not strong:
                return (
                    "liquidation and taker pressure are against entry "
                    f"(liq={liquidation:.3f}, taker_pressure={taker_pressure:.3f})"
                )
            if intent.opportunity_score < self.config.coin_type_liquidation_strong_score:
                return (
                    "liquidation shock requires exceptional score "
                    f"(score={intent.opportunity_score:.1f}, "
                    f"required={self.config.coin_type_liquidation_strong_score:.1f})"
                )
            if aligned_return_3 < self.config.coin_type_liquidation_min_aligned_return_3:
                return (
                    "liquidation shock lacks immediate price continuation "
                    f"(aligned_return_3={aligned_return_3:.4f})"
                )
            if features.trend_quality < self.config.coin_type_liquidation_min_trend_quality:
                return (
                    "liquidation shock trend quality too low "
                    f"(quality={features.trend_quality:.3f})"
                )
            if features.whipsaw_score > self.config.coin_type_liquidation_max_whipsaw:
                return (
                    "liquidation shock is too whipsaw-prone "
                    f"(whipsaw={features.whipsaw_score:.3f})"
                )
            if taker_pressure < self.config.coin_type_liquidation_min_taker_pressure:
                return (
                    "liquidation shock taker flow is not confirming entry "
                    f"(taker_pressure={taker_pressure:.3f})"
                )
            if oi_change < self.config.coin_type_liquidation_min_oi_change:
                return (
                    "liquidation shock lacks open-interest expansion "
                    f"(oi_chg={oi_change:.4f})"
                )

        return ""

    def _has_scalp_override(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        snapshot: CoinTypeSnapshot,
        direction: float,
    ) -> bool:
        if not self.config.high_vol_scalp_enabled:
            return False
        if intent.created_by != "high_vol_scalp":
            return False
        if snapshot.coin_type not in {"liquidation_driven", "trend_high_vol", "large_alt"}:
            return False
        if intent.opportunity_score < self.config.high_vol_scalp_coin_type_min_score:
            return False
        aligned_return_10 = features.return_10 * direction
        aligned_return_3 = features.return_3 * direction
        return (
            aligned_return_10 >= self.config.high_vol_scalp_min_aligned_return_10
            and aligned_return_3 >= self.config.high_vol_scalp_min_aligned_return_3
            and features.trend_strength >= self.config.high_vol_scalp_min_trend_strength
            and features.whipsaw_score <= self.config.high_vol_scalp_max_whipsaw
        )

    def _type_specific_exits(
        self,
        intent: TradeIntent,
        snapshot: CoinTypeSnapshot,
    ) -> TradeIntent:
        if intent.created_by == "high_vol_scalp":
            return intent
        if snapshot.coin_type in {"meme_high_vol", "new_listing"}:
            return replace(
                intent,
                first_take_profit_r=max(intent.first_take_profit_r or 0.0, 2.0),
                first_take_profit_fraction=max(intent.first_take_profit_fraction, 0.20),
                second_take_profit_r=max(intent.second_take_profit_r or 0.0, 3.8),
                second_take_profit_fraction=max(intent.second_take_profit_fraction, 0.20),
                trailing_after_r=max(intent.trailing_after_r, 3.0),
                trailing_distance_r=min(intent.trailing_distance_r, 1.55),
            )
        if snapshot.coin_type in {"liquidation_driven", "trend_high_vol"}:
            return replace(
                intent,
                first_take_profit_r=max(intent.first_take_profit_r or 0.0, 2.6),
                first_take_profit_fraction=max(intent.first_take_profit_fraction, 0.16),
                second_take_profit_r=max(intent.second_take_profit_r or 0.0, 5.0),
                second_take_profit_fraction=max(intent.second_take_profit_fraction, 0.18),
                trailing_after_r=max(intent.trailing_after_r, 4.0),
                trailing_distance_r=min(intent.trailing_distance_r, 1.85),
            )
        if snapshot.coin_type in {"range_chop", "thin_liquidity"}:
            return replace(
                intent,
                first_take_profit_r=max(intent.first_take_profit_r or 0.0, 1.6),
                first_take_profit_fraction=max(intent.first_take_profit_fraction, 0.30),
                trailing_after_r=max(intent.trailing_after_r, 2.0),
                trailing_distance_r=min(intent.trailing_distance_r, 1.20),
            )
        return intent


def _base_symbol(symbol: str) -> str:
    upper = symbol.upper()
    if upper.endswith("USDT"):
        return upper[:-4]
    return upper


def _direction(intent: TradeIntent) -> float:
    if intent.action == TradeAction.OPEN_SHORT:
        return -1.0
    return 1.0
