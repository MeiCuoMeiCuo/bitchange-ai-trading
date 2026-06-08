from __future__ import annotations

from dataclasses import dataclass

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    FeatureSnapshot,
    ModelPrediction,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.strategy.regime_router import RegimeRouter, RegimeSignal


@dataclass
class StrategyCoordinator:
    """Deterministic stand-in for the future LLM strategy coordinator."""

    config: StrategyConfig
    default_risk_fraction: float
    max_leverage: int

    def create_intent(
        self,
        prediction: ModelPrediction,
        features: FeatureSnapshot | None = None,
        ) -> TradeIntent:
        regime_signal = self._regime_signal(features)
        scalp_candidate = self._high_vol_scalp_candidate(prediction, features)
        continuation_candidate = self._high_vol_continuation_candidate(
            prediction,
            features,
        )
        if (
            regime_signal is not None
            and regime_signal.regime == "chop"
            and not scalp_candidate
            and not continuation_candidate
        ):
            return TradeIntent(
                action=TradeAction.HOLD,
                symbol=prediction.symbol,
                confidence=prediction.confidence,
                entry_type=OrderType.LIMIT,
                leverage=self.max_leverage,
                risk_fraction=0.0,
                stop_loss_pct=0.0,
                take_profit_pct=0.0,
                max_hold_seconds=0,
                reason="regime=chop",
                prediction_model=prediction.model_name,
            )

        up = prediction.direction_prob.get("up", 0.0)
        down = prediction.direction_prob.get("down", 0.0)
        edge = prediction.expected_return
        opportunity_score_bonus = (
            10.0
            if (
                regime_signal is not None
                and regime_signal.ready
                and regime_signal.regime == "mixed"
            )
            else 0.0
        )

        action = TradeAction.HOLD
        if (
            (
                prediction.confidence >= self.config.min_signal_confidence
                and abs(edge) >= self.config.min_edge
            )
            or continuation_candidate
        ):
            action = TradeAction.OPEN_LONG if up > down else TradeAction.OPEN_SHORT

        direction = 1.0 if action == TradeAction.OPEN_LONG else -1.0
        aligned_trend_return = prediction.trend_return * direction
        trend_confirmed = self._has_trend_confirmation(
            prediction,
            aligned_trend_return,
        )
        if (
            action != TradeAction.HOLD
            and not trend_confirmed
            and not scalp_candidate
            and not continuation_candidate
        ):
            action = TradeAction.HOLD

        is_strong_trend = (
            action != TradeAction.HOLD
            and prediction.trend_strength >= self.config.strong_trend_min_strength
            and aligned_trend_return >= max(self.config.min_trend_return * 1.5, 0.0015)
        )

        volatility = max(prediction.predicted_volatility, 0.0015)
        stop_loss_pct = min(
            self.config.max_stop_loss_pct,
            max(
                self.config.min_stop_loss_pct,
                volatility * self.config.volatility_stop_multiplier,
            ),
        )
        reward_risk = self.config.target_reward_risk
        if is_strong_trend and self.config.strong_trend_reward_risk > 0:
            reward_risk = self.config.strong_trend_reward_risk
        take_profit_pct = stop_loss_pct * reward_risk
        leverage = self.max_leverage

        if action == TradeAction.HOLD:
            if (
                prediction.confidence >= self.config.min_signal_confidence
                and abs(edge) >= self.config.min_edge
            ):
                reason = (
                    "Signal is strong enough, but hourly trend confirmation is missing "
                    f"(trend_return={prediction.trend_return:.6f}; "
                    f"trend_strength={prediction.trend_strength:.3f})."
                )
            else:
                reason = "Signal edge or confidence is not high enough."
        else:
            reason = "; ".join(prediction.reasons)
            if continuation_candidate:
                reason = (
                    f"{reason}; high_vol_continuation_candidate bypassed "
                    "low-confidence/late-breakout soft gates for downstream "
                    "derivatives validation"
                )
            if scalp_candidate and not trend_confirmed:
                reason = (
                    f"{reason}; high_vol_scalp_candidate bypassed hourly trend "
                    "confirmation for downstream derivatives validation"
                )
            if is_strong_trend:
                reason = f"{reason}; hourly trend hold enabled"
        reason = self._with_regime_reason(reason, regime_signal, opportunity_score_bonus)

        max_hold_seconds = self.config.default_max_hold_seconds
        breakeven_after_r = self.config.breakeven_after_r
        trailing_after_r = self.config.trailing_after_r
        trailing_distance_r = self.config.trailing_distance_r
        if is_strong_trend:
            if self.config.strong_trend_max_hold_seconds > 0:
                max_hold_seconds = self.config.strong_trend_max_hold_seconds
            if self.config.strong_trend_breakeven_after_r > 0:
                breakeven_after_r = self.config.strong_trend_breakeven_after_r
            if self.config.strong_trend_trailing_after_r > 0:
                trailing_after_r = self.config.strong_trend_trailing_after_r
            if self.config.strong_trend_trailing_distance_r > 0:
                trailing_distance_r = self.config.strong_trend_trailing_distance_r

        return TradeIntent(
            action=action,
            symbol=prediction.symbol,
            confidence=prediction.confidence,
            entry_type=OrderType.LIMIT,
            leverage=leverage,
            risk_fraction=self.default_risk_fraction,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            max_hold_seconds=max_hold_seconds,
            reason=reason,
            breakeven_after_r=breakeven_after_r,
            breakeven_buffer_pct=self.config.breakeven_buffer_pct,
            trailing_after_r=trailing_after_r,
            trailing_distance_r=trailing_distance_r,
            exit_if_no_profit_after_seconds=self.config.exit_if_no_profit_after_seconds,
            no_profit_buffer_pct=self.config.no_profit_buffer_pct,
            progress_check_seconds=self.config.progress_check_seconds,
            min_progress_r=self.config.min_progress_r,
            first_take_profit_r=self.config.first_take_profit_r,
            first_take_profit_fraction=self.config.first_take_profit_fraction,
            second_take_profit_r=self.config.second_take_profit_r,
            second_take_profit_fraction=self.config.second_take_profit_fraction,
            profit_protection_min_favorable_r=(
                self.config.profit_protection_min_favorable_r
                if self.config.profit_protection_enabled
                else 0.0
            ),
            profit_protection_drawdown_r=(
                self.config.profit_protection_drawdown_r
                if self.config.profit_protection_enabled
                else 0.0
            ),
            profit_protection_min_current_r=(
                self.config.profit_protection_min_current_r
                if self.config.profit_protection_enabled
                else 0.0
            ),
            opportunity_score_bonus=opportunity_score_bonus,
            created_by=(
                "high_vol_continuation_candidate"
                if continuation_candidate and action != TradeAction.HOLD
                else "high_vol_scalp_candidate"
                if scalp_candidate and not trend_confirmed and action != TradeAction.HOLD
                else "strategy_coordinator"
            ),
            prediction_model=prediction.model_name,
        )

    def _has_trend_confirmation(
        self,
        prediction: ModelPrediction,
        aligned_trend_return: float,
    ) -> bool:
        if self.config.min_trend_strength <= 0 and self.config.min_trend_return <= 0:
            return True
        return (
            prediction.trend_strength >= self.config.min_trend_strength
            and aligned_trend_return >= self.config.min_trend_return
        )

    def _regime_signal(self, features: FeatureSnapshot | None) -> RegimeSignal | None:
        if features is None:
            return None
        return RegimeRouter().signal(features)

    def _high_vol_scalp_candidate(
        self,
        prediction: ModelPrediction,
        features: FeatureSnapshot | None,
    ) -> bool:
        if features is None or not self.config.high_vol_scalp_enabled:
            return False
        if prediction.confidence < self.config.min_signal_confidence:
            return False
        if abs(prediction.expected_return) < self.config.min_edge:
            return False

        up = prediction.direction_prob.get("up", 0.0)
        down = prediction.direction_prob.get("down", 0.0)
        direction = 1.0 if up > down else -1.0
        aligned_return_10 = features.return_10 * direction
        aligned_return_3 = features.return_3 * direction
        return (
            aligned_return_10 >= self.config.high_vol_scalp_min_aligned_return_10
            and aligned_return_3 >= self.config.high_vol_scalp_min_aligned_return_3
            and features.trend_strength >= self.config.high_vol_scalp_min_trend_strength
            and features.whipsaw_score <= self.config.high_vol_scalp_max_whipsaw
        )

    def _high_vol_continuation_candidate(
        self,
        prediction: ModelPrediction,
        features: FeatureSnapshot | None,
    ) -> bool:
        if features is None or not self.config.high_vol_continuation_enabled:
            return False
        if prediction.confidence < self.config.high_vol_continuation_min_confidence:
            return False
        if abs(prediction.expected_return) < self.config.high_vol_continuation_min_edge:
            return False
        if features.ewma_volatility < self.config.high_vol_continuation_min_volatility:
            return False

        up = prediction.direction_prob.get("up", 0.0)
        down = prediction.direction_prob.get("down", 0.0)
        directional_prob = max(up, down)
        if directional_prob < self.config.high_vol_continuation_min_direction_prob:
            return False

        direction = 1.0 if up > down else -1.0
        aligned_return_10 = features.return_10 * direction
        aligned_return_3 = features.return_3 * direction
        return (
            aligned_return_10
            >= self.config.high_vol_continuation_min_aligned_return_10
            and aligned_return_3
            >= self.config.high_vol_continuation_min_aligned_return_3
            and features.trend_strength
            >= self.config.high_vol_continuation_min_trend_strength
            and features.whipsaw_score
            <= self.config.high_vol_continuation_max_whipsaw
        )

    def _with_regime_reason(
        self,
        reason: str,
        signal: RegimeSignal | None,
        opportunity_score_bonus: float,
    ) -> str:
        if signal is None:
            return reason
        if not signal.ready:
            return (
                "regime=warming; "
                f"bars={signal.history_bars}; "
                f"required={RegimeRouter().period + 1}; {reason}"
            )
        regime_reason = (
            f"regime={signal.regime}; adx={signal.adx:.1f}; ci={signal.choppiness:.1f}"
        )
        if opportunity_score_bonus > 0:
            regime_reason = (
                f"{regime_reason}; opportunity_score_bonus={opportunity_score_bonus:.1f}"
            )
        return f"{regime_reason}; {reason}"
