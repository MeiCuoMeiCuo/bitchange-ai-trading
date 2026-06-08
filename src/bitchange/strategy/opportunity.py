from __future__ import annotations

from dataclasses import dataclass, replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    ModelPrediction,
    TradeAction,
    TradeIntent,
)


@dataclass(frozen=True)
class OpportunityBreakdown:
    model: float
    trend: float
    derivatives: float
    execution: float
    stage: float

    @property
    def total(self) -> float:
        return self.model + self.trend + self.derivatives + self.execution + self.stage


class OpportunityScorer:
    """Score candidate entries before they reach sizing and account allocation."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        prediction: ModelPrediction,
        derivatives: DerivativesSnapshot | None,
    ) -> TradeIntent:
        if not self.config.opportunity_scoring_enabled:
            return intent
        if intent.action == TradeAction.HOLD:
            return intent

        direction = self._direction(intent)
        is_scalp = self._is_high_vol_scalp(intent)
        breakdown = self._breakdown(
            direction,
            intent,
            features,
            prediction,
            derivatives,
            is_scalp,
        )
        score = max(0.0, min(100.0, breakdown.total))
        tier = self._tier(score)
        min_opportunity_score = (
            self.config.min_opportunity_score
            + max(0.0, intent.opportunity_score_bonus)
        )
        if is_scalp:
            min_opportunity_score = min(
                min_opportunity_score,
                self.config.high_vol_scalp_min_opportunity_score,
            )
            if tier == "" and score >= min_opportunity_score:
                tier = "SCALP"
        if score < min_opportunity_score or tier == "":
            return replace(
                intent,
                action=TradeAction.HOLD,
                opportunity_score=score,
                opportunity_tier="REJECT",
                reason=(
                    "Entry blocked because opportunity score is too low "
                    f"(score={score:.1f}, min={min_opportunity_score:.1f}, "
                    f"model={breakdown.model:.1f}, trend={breakdown.trend:.1f}, "
                    f"derivatives={breakdown.derivatives:.1f}, execution={breakdown.execution:.1f}, "
                    f"stage={breakdown.stage:.1f})."
                ),
            )

        max_correlated_accounts = self._max_correlated_accounts(tier)
        risk_multiplier = self._risk_multiplier(tier)
        return replace(
            intent,
            risk_fraction=intent.risk_fraction * risk_multiplier,
            opportunity_score=score,
            opportunity_tier=tier,
            max_correlated_accounts=max_correlated_accounts,
            reason=(
                f"{intent.reason}; opportunity_score={score:.1f}; "
                f"opportunity_tier={tier}; "
                f"score_parts=model:{breakdown.model:.1f},trend:{breakdown.trend:.1f},"
                f"derivatives:{breakdown.derivatives:.1f},execution:{breakdown.execution:.1f},"
                f"stage:{breakdown.stage:.1f}; risk_multiplier={risk_multiplier:.2f}; "
                f"tier_account_cap={max_correlated_accounts}"
            ),
        )

    def _breakdown(
        self,
        direction: float,
        intent: TradeIntent,
        features: FeatureSnapshot,
        prediction: ModelPrediction,
        derivatives: DerivativesSnapshot | None,
        is_scalp: bool,
    ) -> OpportunityBreakdown:
        aligned_return_3 = features.return_3 * direction
        aligned_return_10 = features.return_10 * direction
        directional_prob = (
            prediction.direction_prob.get("up", 0.0)
            if direction > 0
            else prediction.direction_prob.get("down", 0.0)
        )
        opposite_prob = (
            prediction.direction_prob.get("down", 0.0)
            if direction > 0
            else prediction.direction_prob.get("up", 0.0)
        )
        prob_edge = max(0.0, directional_prob - opposite_prob)

        model = (
            10.0 * prediction.confidence
            + 6.0 * _clamp(prob_edge / 0.70)
            + 4.0 * _clamp(abs(prediction.expected_return) / 0.006)
        )
        trend = (
            8.0 * _clamp(features.trend_strength / 0.85)
            + 7.0 * _clamp(max(aligned_return_10, 0.0) / 0.018)
            + 5.0 * _clamp(max(aligned_return_3, 0.0) / 0.008)
            + 4.0 * _clamp(features.trend_quality)
            + 3.0 * _clamp(1.0 - features.whipsaw_score)
        )
        derivatives_score = self._derivatives_score(direction, derivatives, is_scalp)
        execution = self._execution_score(direction, features)
        stage = self._stage_score(direction, features, derivatives, is_scalp)
        if intent.confidence >= 0.82 and aligned_return_10 > 0:
            model += 1.5
        return OpportunityBreakdown(
            model=min(20.0, model),
            trend=min(27.0, trend),
            derivatives=derivatives_score,
            execution=execution,
            stage=stage,
        )

    def _derivatives_score(
        self,
        direction: float,
        derivatives: DerivativesSnapshot | None,
        is_scalp: bool,
    ) -> float:
        if derivatives is None:
            return 12.0

        taker = derivatives.taker_buy_sell_ratio
        oi_change = derivatives.open_interest_change_pct
        funding = derivatives.funding_rate
        global_lsr = derivatives.global_long_short_ratio
        top_pos = derivatives.top_trader_position_ratio
        liquidation_imbalance = derivatives.liquidation_imbalance

        score = 0.0
        if taker is None:
            score += 5.0
        elif direction > 0:
            score += 10.0 * _clamp((taker - 0.92) / 0.28)
        else:
            score += 10.0 * _clamp((1.18 - taker) / 0.28)

        if oi_change is None:
            score += 4.0
        elif oi_change >= 0:
            score += 8.0 * _clamp(oi_change / 0.02)
        elif is_scalp:
            score += 8.0 * _clamp(abs(oi_change) / 0.02)
        else:
            score += 2.0 * _clamp((oi_change + 0.01) / 0.01)

        crowded = False
        if direction > 0:
            crowded = (
                funding is not None
                and funding > self.config.min_stop_loss_pct * 0.05
                and any(
                    ratio is not None and ratio > 2.2
                    for ratio in [global_lsr, top_pos]
                )
            )
        else:
            crowded = (
                funding is not None
                and funding < -self.config.min_stop_loss_pct * 0.05
                and any(
                    ratio is not None and ratio < 0.50
                    for ratio in [global_lsr, top_pos]
                )
            )
        score += 7.0 if not crowded else 1.0
        if liquidation_imbalance is not None:
            aligned_liquidation = liquidation_imbalance * direction
            score += 3.0 * _clamp((aligned_liquidation + 0.20) / 0.70)
            if aligned_liquidation < -0.45:
                score -= 2.0
        return max(0.0, min(25.0, score))

    def _execution_score(self, direction: float, features: FeatureSnapshot) -> float:
        score = 0.0
        score += 5.0 * _clamp((0.0020 - features.max_spread_pct) / 0.0020)

        aligned_imbalance = features.order_book_imbalance * direction
        score += 5.0 * _clamp((aligned_imbalance + 0.25) / 0.75)

        if direction > 0:
            not_chasing = 1.0 - _clamp((features.range_position - 0.82) / 0.18)
        else:
            not_chasing = 1.0 - _clamp((0.18 - features.range_position) / 0.18)
        score += 5.0 * not_chasing
        return min(15.0, score)

    def _stage_score(
        self,
        direction: float,
        features: FeatureSnapshot,
        derivatives: DerivativesSnapshot | None,
        is_scalp: bool,
    ) -> float:
        aligned_return_3 = features.return_3 * direction
        aligned_return_10 = features.return_10 * direction
        oi_change = None if derivatives is None else derivatives.open_interest_change_pct
        liquidation_imbalance = (
            None if derivatives is None else derivatives.liquidation_imbalance
        )

        score = 8.0
        if aligned_return_10 > 0 and aligned_return_3 > 0:
            score += 4.0
        if aligned_return_10 > 0.025:
            score -= 4.0
        if features.range_position >= 0.96 and direction > 0:
            score -= 3.0
        if features.range_position <= 0.04 and direction < 0:
            score -= 3.0
        if oi_change is not None and oi_change < 0 and not is_scalp:
            score -= 3.0
        elif oi_change is not None and oi_change < 0 and aligned_return_10 > 0:
            score += 2.0
        if liquidation_imbalance is not None:
            aligned_liquidation = liquidation_imbalance * direction
            if aligned_liquidation > 0.40 and aligned_return_3 > 0:
                score += 2.0
            elif aligned_liquidation < -0.40:
                score -= 2.0
        if features.market_regime == "trend":
            score += 1.0
        return max(0.0, min(13.0, score))

    def _tier(self, score: float) -> str:
        if score >= self.config.tier_a_opportunity_score:
            return "A"
        if score >= self.config.tier_b_opportunity_score:
            return "B"
        if score >= self.config.tier_c_opportunity_score:
            return "C"
        return ""

    def _max_correlated_accounts(self, tier: str) -> int:
        if tier == "A":
            return self.config.tier_a_max_correlated_accounts
        if tier == "B":
            return self.config.tier_b_max_correlated_accounts
        if tier == "SCALP":
            return min(1, self.config.tier_c_max_correlated_accounts)
        return self.config.tier_c_max_correlated_accounts

    def _risk_multiplier(self, tier: str) -> float:
        if tier == "A":
            return self.config.tier_a_risk_multiplier
        if tier == "B":
            return self.config.tier_b_risk_multiplier
        if tier == "SCALP":
            return min(0.55, self.config.tier_c_risk_multiplier)
        return self.config.tier_c_risk_multiplier

    def _direction(self, intent: TradeIntent) -> float:
        if intent.action == TradeAction.OPEN_LONG:
            return 1.0
        return -1.0

    def _is_high_vol_scalp(self, intent: TradeIntent) -> bool:
        return (
            self.config.high_vol_scalp_enabled
            and intent.created_by == "high_vol_scalp"
        )


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
