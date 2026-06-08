from __future__ import annotations

from dataclasses import replace

from bitchange.core.types import (
    PortfolioState,
    RiskConfig,
    RiskDecision,
    TradeAction,
    TradeIntent,
)

MAJOR_CORRELATED_BASES = {
    "BTC",
    "ETH",
    "SOL",
    "BNB",
    "XRP",
    "ADA",
    "DOGE",
    "AVAX",
    "LINK",
    "DOT",
    "LTC",
    "BCH",
    "NEAR",
    "APT",
    "ARB",
    "OP",
    "SUI",
    "TON",
    "INJ",
    "SEI",
    "TRX",
    "FET",
    "RENDER",
    "AAVE",
    "UNI",
    "FIL",
    "ATOM",
}


class RiskEngine:
    def __init__(self, config: RiskConfig) -> None:
        self.config = config

    def evaluate(
        self,
        intent: TradeIntent,
        portfolio: PortfolioState,
        current_price: float,
        timestamp: float = 0.0,
    ) -> RiskDecision:
        if intent.action == TradeAction.HOLD:
            return RiskDecision(False, "HOLD intent does not create an order.")

        if intent.action == TradeAction.OPEN_SHORT and not self.config.allow_short:
            return RiskDecision(False, "Short trading is disabled.")

        if intent.confidence < self.config.min_confidence:
            return RiskDecision(False, "Confidence below risk threshold.")

        if current_price <= 0:
            return RiskDecision(False, "Invalid current price.")

        if intent.stop_loss_pct <= 0:
            return RiskDecision(False, "Stop loss is required.")

        if intent.symbol in portfolio.positions and not self.config.allow_pyramiding:
            return RiskDecision(False, "Pyramiding is disabled for existing position.")

        daily_loss = -min(portfolio.realized_pnl, 0.0)
        if daily_loss >= portfolio.starting_equity * self.config.max_daily_loss_fraction:
            return RiskDecision(False, "Daily loss limit reached.")

        adjusted = intent
        if intent.leverage > self.config.max_leverage:
            adjusted = replace(intent, leverage=self.config.max_leverage)

        kelly_enabled = self._kelly_enabled_for_intent(adjusted)
        if kelly_enabled:
            risk_fraction = self._kelly_risk_fraction(adjusted)
            risk_limit_fraction = self.config.max_kelly_risk_per_trade
        else:
            risk_fraction = min(
                adjusted.risk_fraction, self.config.max_risk_per_trade_fraction
            )
            risk_limit_fraction = self.config.max_risk_per_trade_fraction
        reason_parts = ["Allowed by risk engine."]
        if self._loss_cooldown_should_apply(portfolio, timestamp):
            risk_fraction *= 0.5
            reason_parts.append(
                f"portfolio loss cooldown active until {portfolio.cooldown_until:.0f}; "
                "risk scaled by 0.50"
            )
        adjusted = replace(adjusted, risk_fraction=risk_fraction)

        risk_budget = portfolio.equity * risk_fraction
        quantity = risk_budget / (current_price * adjusted.stop_loss_pct)
        notional = quantity * current_price
        margin = notional / max(adjusted.leverage, 1)
        quantity, notional, margin = self._apply_minimum_margin_floor(
            adjusted,
            portfolio,
            current_price,
            risk_limit_fraction,
            quantity,
            notional,
            margin,
            reason_parts,
        )

        max_trade_margin = portfolio.equity * self.config.max_margin_fraction_per_trade
        if margin > max_trade_margin:
            scale = max_trade_margin / margin
            quantity *= scale
            notional = quantity * current_price
            margin = max_trade_margin

        total_margin_after = portfolio.total_margin_used() + margin
        max_total_margin = portfolio.equity * self.config.max_total_margin_fraction
        if total_margin_after > max_total_margin:
            remaining_margin = max_total_margin - portfolio.total_margin_used()
            if remaining_margin <= 0:
                return RiskDecision(False, "Total margin limit reached.")
            scale = remaining_margin / margin
            quantity *= scale
            notional = quantity * current_price
            margin = remaining_margin

        correlated_cap = portfolio.equity * self.config.max_correlated_notional_fraction
        if correlated_cap > 0:
            correlated_notional = self._correlated_open_notional(
                adjusted.symbol,
                portfolio,
            )
            remaining_correlated_notional = correlated_cap - correlated_notional
            if remaining_correlated_notional <= 0:
                return RiskDecision(
                    False,
                    "Correlated notional limit reached.",
                )
            if notional > remaining_correlated_notional:
                scale = remaining_correlated_notional / notional
                quantity *= scale
                notional = quantity * current_price
                margin *= scale
                reason_parts.append(
                    "position scaled by correlated notional cap "
                    f"(correlated_notional={correlated_notional:.2f}, "
                    f"cap={correlated_cap:.2f})"
                )

        minimum_margin = self._minimum_margin_target(
            adjusted,
            portfolio,
            risk_limit_fraction,
        )
        if minimum_margin > 0 and margin < minimum_margin * 0.999:
            return RiskDecision(
                False,
                "Position margin below minimum after portfolio caps "
                f"(margin={margin:.2f}, minimum={minimum_margin:.2f}).",
            )

        estimated_loss = notional * adjusted.stop_loss_pct
        if estimated_loss > portfolio.equity * risk_limit_fraction * 1.001:
            return RiskDecision(False, "Estimated loss exceeds risk limit.")

        if quantity <= 0:
            return RiskDecision(False, "Position size became zero after risk checks.")

        if portfolio.equity > 0:
            adjusted = replace(adjusted, risk_fraction=estimated_loss / portfolio.equity)

        return RiskDecision(
            True,
            "; ".join(reason_parts),
            intent=adjusted,
            suggested_quantity=quantity,
            estimated_margin=margin,
            estimated_loss=estimated_loss,
        )

    def _kelly_enabled_for_intent(self, intent: TradeIntent) -> bool:
        if not self.config.use_kelly:
            return False
        return intent.prediction_model == "gbm"

    def _kelly_risk_fraction(self, intent: TradeIntent) -> float:
        if intent.stop_loss_pct <= 0 or intent.take_profit_pct <= 0:
            return 0.0
        b = intent.take_profit_pct / intent.stop_loss_pct
        if b <= 0:
            return 0.0
        raw_fraction = (intent.confidence * (b + 1.0) - 1.0) / b
        fractional_kelly = max(0.0, raw_fraction) * self.config.kelly_fraction
        return min(fractional_kelly, self.config.max_kelly_risk_per_trade)

    def _apply_minimum_margin_floor(
        self,
        intent: TradeIntent,
        portfolio: PortfolioState,
        current_price: float,
        risk_limit_fraction: float,
        quantity: float,
        notional: float,
        margin: float,
        reason_parts: list[str],
    ) -> tuple[float, float, float]:
        floor = self._minimum_margin_floor(portfolio)
        if floor <= 0 or margin >= floor or portfolio.equity <= 0:
            return quantity, notional, margin

        min_score = max(0.0, self.config.min_margin_opportunity_score)
        if min_score > 0 and intent.opportunity_score < min_score:
            return quantity, notional, margin

        max_margin_by_risk = (
            portfolio.equity
            * risk_limit_fraction
            / max(intent.stop_loss_pct * max(intent.leverage, 1), 1e-9)
        )
        target_margin = min(floor, max_margin_by_risk)
        if target_margin <= margin:
            return quantity, notional, margin

        scale = target_margin / max(margin, 1e-12)
        reason_parts.append(
            "position scaled up to minimum margin floor "
            f"(floor={floor:.2f}, applied={target_margin:.2f}, "
            f"score={intent.opportunity_score:.1f})"
        )
        return quantity * scale, notional * scale, target_margin

    def _minimum_margin_target(
        self,
        intent: TradeIntent,
        portfolio: PortfolioState,
        risk_limit_fraction: float,
    ) -> float:
        floor = self._minimum_margin_floor(portfolio)
        if floor <= 0 or portfolio.equity <= 0:
            return 0.0
        min_score = max(0.0, self.config.min_margin_opportunity_score)
        if min_score > 0 and intent.opportunity_score < min_score:
            return 0.0
        max_margin_by_risk = (
            portfolio.equity
            * risk_limit_fraction
            / max(intent.stop_loss_pct * max(intent.leverage, 1), 1e-9)
        )
        return min(floor, max_margin_by_risk)

    def _minimum_margin_floor(self, portfolio: PortfolioState) -> float:
        fixed_floor = max(0.0, self.config.min_margin_usdt_per_trade)
        fraction_floor = 0.0
        if portfolio.equity > 0 and self.config.min_margin_fraction_per_trade > 0:
            fraction_floor = portfolio.equity * self.config.min_margin_fraction_per_trade
        return max(fixed_floor, fraction_floor)

    def _loss_cooldown_should_apply(
        self,
        portfolio: PortfolioState,
        timestamp: float,
    ) -> bool:
        if self.config.cooldown_after_losses_seconds <= 0:
            return False
        if portfolio.cooldown_until > timestamp:
            return True
        if not self._loss_streak_triggered(portfolio.recent_trade_results):
            return False
        portfolio.cooldown_until = timestamp + self.config.cooldown_after_losses_seconds
        return True

    def _loss_streak_triggered(self, results: list[float]) -> bool:
        losses = [value < 0 for value in results[-8:]]
        if len(losses) >= self.config.max_consecutive_losses and all(
            losses[-self.config.max_consecutive_losses:]
        ):
            return True
        return len(losses) >= 8 and sum(1 for lost in losses if lost) >= 6

    def _correlated_open_notional(
        self,
        symbol: str,
        portfolio: PortfolioState,
    ) -> float:
        total = 0.0
        for position_symbol, position in portfolio.positions.items():
            if self._symbol_correlation(symbol, position_symbol, portfolio) <= 0.6:
                continue
            total += position.quantity * position.entry_price
        return total

    def _symbol_correlation(
        self,
        left: str,
        right: str,
        portfolio: PortfolioState,
    ) -> float:
        matrix = portfolio.corr_matrix or {}
        if left in matrix and right in matrix[left]:
            return float(matrix[left][right])
        if right in matrix and left in matrix[right]:
            return float(matrix[right][left])
        return _fallback_correlation(left, right)


def _fallback_correlation(left: str, right: str) -> float:
    left_base = _base_asset(left)
    right_base = _base_asset(right)
    if not left_base or not right_base:
        return 0.0
    if left_base == right_base:
        return 1.0
    if left_base in MAJOR_CORRELATED_BASES and right_base in MAJOR_CORRELATED_BASES:
        return 0.75
    return 0.0


def _base_asset(symbol: str) -> str:
    base = symbol.upper()
    for suffix in ("USDT", "USDC", "BUSD", "USD"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base.lstrip("0123456789")
