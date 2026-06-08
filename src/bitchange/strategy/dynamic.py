from __future__ import annotations

from dataclasses import replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, PortfolioState, TradeAction, TradeIntent


class DynamicTradeAdapter:
    """Adapts entry quality, sizing, and holding rules to current market/account state."""

    def __init__(
        self,
        config: StrategyConfig,
        fee_rate: float,
        slippage_rate: float,
    ) -> None:
        self.config = config
        self.round_trip_cost = max(0.0, 2.0 * (fee_rate + slippage_rate))

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        portfolio: PortfolioState,
        last_prices: dict[str, float],
    ) -> TradeIntent:
        if not self.config.dynamic_parameters_enabled:
            return intent
        if intent.action == TradeAction.HOLD:
            return intent

        min_score = self._dynamic_min_score(features, portfolio, last_prices)
        if self._is_high_vol_scalp(intent):
            min_score = min(min_score, self.config.high_vol_scalp_min_opportunity_score)
        if (
            self.config.opportunity_scoring_enabled
            and min_score > 0
            and intent.opportunity_score < min_score
        ):
            return replace(
                intent,
                action=TradeAction.HOLD,
                reason=(
                    "Dynamic quality gate blocked entry "
                    f"(score={intent.opportunity_score:.1f}, required={min_score:.1f})."
                ),
            )

        if self._reward_is_too_thin(intent):
            return replace(
                intent,
                action=TradeAction.HOLD,
                reason=(
                    "Fee-aware gate blocked entry because reward is too thin "
                    f"(take_profit={intent.take_profit_pct:.4f}, "
                    f"round_trip_cost={self.round_trip_cost:.4f})."
                ),
            )

        drawdown = self._account_drawdown(portfolio, last_prices)
        if (
            self.config.account_drawdown_hard_pct > 0
            and drawdown >= self.config.account_drawdown_hard_pct
        ):
            return replace(
                intent,
                action=TradeAction.HOLD,
                reason=(
                    "Account drawdown circuit breaker blocked new entries "
                    f"(drawdown={drawdown:.2%})."
                ),
            )

        risk_multiplier = self._risk_multiplier(features, drawdown)
        adjusted = intent
        if risk_multiplier < 0.999:
            adjusted = replace(
                adjusted,
                risk_fraction=adjusted.risk_fraction * risk_multiplier,
                reason=(
                    f"{adjusted.reason}; dynamic risk multiplier="
                    f"{risk_multiplier:.2f}"
                ),
            )

        stop_loss_pct = adjusted.stop_loss_pct
        take_profit_pct = adjusted.take_profit_pct
        max_hold_seconds = adjusted.max_hold_seconds
        if self._is_clean_trend(features):
            if self.config.dynamic_trend_reward_multiplier > 0:
                take_profit_pct *= self.config.dynamic_trend_reward_multiplier
            if self.config.dynamic_trend_hold_multiplier > 0:
                max_hold_seconds = int(
                    max_hold_seconds * self.config.dynamic_trend_hold_multiplier
                )
                if self.config.dynamic_max_hold_seconds > 0:
                    max_hold_seconds = min(
                        max_hold_seconds,
                        self.config.dynamic_max_hold_seconds,
                    )

        if (
            self.config.dynamic_extreme_volatility_threshold > 0
            and features.ewma_volatility
            >= self.config.dynamic_extreme_volatility_threshold
        ):
            stop_loss_pct = min(
                self.config.max_stop_loss_pct,
                max(stop_loss_pct, features.ewma_volatility * 4.5),
            )
            take_profit_pct = max(take_profit_pct, stop_loss_pct * 5.0)
        elif (
            self.config.dynamic_high_volatility_threshold > 0
            and features.ewma_volatility >= self.config.dynamic_high_volatility_threshold
        ):
            stop_loss_pct = min(
                self.config.max_stop_loss_pct,
                max(stop_loss_pct, features.ewma_volatility * 3.8),
            )
            take_profit_pct = max(take_profit_pct, stop_loss_pct * 5.5)

        if (
            stop_loss_pct != adjusted.stop_loss_pct
            or take_profit_pct != adjusted.take_profit_pct
            or max_hold_seconds != adjusted.max_hold_seconds
        ):
            adjusted = replace(
                adjusted,
                stop_loss_pct=stop_loss_pct,
                take_profit_pct=take_profit_pct,
                max_hold_seconds=max_hold_seconds,
                reason=(
                    f"{adjusted.reason}; dynamic_params "
                    f"sl={stop_loss_pct:.4f},tp={take_profit_pct:.4f},"
                    f"hold={max_hold_seconds}s"
                ),
            )
        return adjusted

    def _dynamic_min_score(
        self,
        features: FeatureSnapshot,
        portfolio: PortfolioState,
        last_prices: dict[str, float],
    ) -> float:
        base = self.config.dynamic_min_score_base or self.config.min_opportunity_score
        required = base
        if self.config.dynamic_chop_score_add > 0 and features.whipsaw_score > 0.50:
            required += self.config.dynamic_chop_score_add * min(
                1.0,
                (features.whipsaw_score - 0.50) / 0.35,
            )
        if (
            self.config.dynamic_low_quality_score_add > 0
            and features.trend_quality < self.config.min_trend_quality
        ):
            required += self.config.dynamic_low_quality_score_add
        if (
            self.config.dynamic_extreme_volatility_threshold > 0
            and features.ewma_volatility
            >= self.config.dynamic_extreme_volatility_threshold
        ):
            required += self.config.dynamic_extreme_volatility_score_add
        elif (
            self.config.dynamic_high_volatility_threshold > 0
            and features.ewma_volatility >= self.config.dynamic_high_volatility_threshold
        ):
            required += self.config.dynamic_high_volatility_score_add

        drawdown = self._account_drawdown(portfolio, last_prices)
        if (
            self.config.account_drawdown_soft_pct > 0
            and self.config.account_drawdown_score_add > 0
            and drawdown >= self.config.account_drawdown_soft_pct
        ):
            required += self.config.account_drawdown_score_add
        return required

    def _reward_is_too_thin(self, intent: TradeIntent) -> bool:
        multiplier = self.config.fee_aware_min_reward_to_cost
        if multiplier <= 0 or self.round_trip_cost <= 0:
            return False
        return intent.take_profit_pct < self.round_trip_cost * multiplier

    def _is_high_vol_scalp(self, intent: TradeIntent) -> bool:
        return (
            self.config.high_vol_scalp_enabled
            and intent.created_by == "high_vol_scalp"
        )

    def _risk_multiplier(self, features: FeatureSnapshot, drawdown: float) -> float:
        multiplier = 1.0
        if (
            self.config.dynamic_extreme_volatility_threshold > 0
            and features.ewma_volatility
            >= self.config.dynamic_extreme_volatility_threshold
        ):
            multiplier *= self.config.dynamic_extreme_volatility_risk_multiplier
        elif (
            self.config.dynamic_high_volatility_threshold > 0
            and features.ewma_volatility >= self.config.dynamic_high_volatility_threshold
        ):
            multiplier *= self.config.dynamic_high_volatility_risk_multiplier

        if (
            self.config.account_drawdown_soft_pct > 0
            and self.config.account_drawdown_min_risk_multiplier > 0
            and drawdown >= self.config.account_drawdown_soft_pct
        ):
            hard = self.config.account_drawdown_hard_pct
            if hard <= self.config.account_drawdown_soft_pct:
                drawdown_multiplier = self.config.account_drawdown_min_risk_multiplier
            else:
                progress = min(
                    1.0,
                    (drawdown - self.config.account_drawdown_soft_pct)
                    / (hard - self.config.account_drawdown_soft_pct),
                )
                drawdown_multiplier = (
                    1.0
                    - progress
                    * (1.0 - self.config.account_drawdown_min_risk_multiplier)
                )
            multiplier *= max(
                self.config.account_drawdown_min_risk_multiplier,
                drawdown_multiplier,
            )
        return max(0.0, min(1.0, multiplier))

    def _account_drawdown(
        self,
        portfolio: PortfolioState,
        last_prices: dict[str, float],
    ) -> float:
        if portfolio.starting_equity <= 0:
            return 0.0
        equity = portfolio.equity + portfolio.unrealized_pnl(last_prices)
        return max(0.0, (portfolio.starting_equity - equity) / portfolio.starting_equity)

    def _is_clean_trend(self, features: FeatureSnapshot) -> bool:
        return (
            features.trend_strength >= max(self.config.strong_trend_min_strength, 0.78)
            and features.trend_quality >= max(self.config.min_trend_quality, 0.62)
            and features.whipsaw_score <= max(0.20, self.config.max_whipsaw_score)
        )
