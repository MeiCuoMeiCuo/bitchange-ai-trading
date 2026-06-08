from __future__ import annotations

import itertools

from bitchange.core.types import (
    Order,
    OrderSide,
    PortfolioState,
    Position,
    PositionSide,
    RiskDecision,
    TradeAction,
)


class PaperBroker:
    def __init__(
        self,
        portfolio: PortfolioState,
        fee_rate: float = 0.0004,
        slippage_rate: float | None = None,
        taker_slippage_bps: float = 5.0,
        maker_slippage_bps: float = 1.0,
        stop_gap_bps: float = 8.0,
    ) -> None:
        self.portfolio = portfolio
        self.fee_rate = fee_rate
        if slippage_rate is not None:
            taker_slippage_bps = slippage_rate * 10_000.0
            maker_slippage_bps = slippage_rate * 10_000.0
        self.taker_slippage_bps = max(0.0, taker_slippage_bps)
        self.maker_slippage_bps = max(0.0, maker_slippage_bps)
        self.stop_gap_bps = max(0.0, stop_gap_bps)
        self._ids = itertools.count(1)
        self.orders: list[Order] = []
        self.closed_trades: list[dict[str, float | str]] = []
        self.partial_closes: list[dict[str, float | str]] = []
        self._pending_partial_closes: list[dict[str, float | str]] = []
        self.funding_paid = 0.0
        self.funding_events: list[dict[str, float | str]] = []
        self._last_mark_prices: dict[str, float] = {}

    def execute(self, decision: RiskDecision, price: float, timestamp: float) -> Order | None:
        if not decision.allowed or decision.intent is None:
            return None

        intent = decision.intent
        if intent.action not in {TradeAction.OPEN_LONG, TradeAction.OPEN_SHORT}:
            return None

        side = OrderSide.BUY if intent.action == TradeAction.OPEN_LONG else OrderSide.SELL
        position_side = (
            PositionSide.LONG if intent.action == TradeAction.OPEN_LONG else PositionSide.SHORT
        )
        fill_price = self._entry_fill_price(position_side, price)
        self._last_mark_prices[intent.symbol] = fill_price
        fee = decision.suggested_quantity * fill_price * self.fee_rate
        self.portfolio.equity -= fee
        self.portfolio.fees_paid += fee

        if position_side == PositionSide.LONG:
            stop_loss = fill_price * (1 - intent.stop_loss_pct)
            take_profit = fill_price * (1 + intent.take_profit_pct)
        else:
            stop_loss = fill_price * (1 + intent.stop_loss_pct)
            take_profit = fill_price * (1 - intent.take_profit_pct)
        initial_risk_per_unit = abs(fill_price - stop_loss)

        self.portfolio.positions[intent.symbol] = Position(
            symbol=intent.symbol,
            side=position_side,
            quantity=decision.suggested_quantity,
            initial_quantity=decision.suggested_quantity,
            entry_price=fill_price,
            leverage=intent.leverage,
            opened_at=timestamp,
            stop_loss=stop_loss,
            take_profit=take_profit,
            max_hold_seconds=intent.max_hold_seconds,
            initial_risk_per_unit=initial_risk_per_unit,
            breakeven_after_r=intent.breakeven_after_r,
            breakeven_buffer_pct=intent.breakeven_buffer_pct,
            trailing_after_r=intent.trailing_after_r,
            trailing_distance_r=intent.trailing_distance_r,
            exit_if_no_profit_after_seconds=intent.exit_if_no_profit_after_seconds,
            no_profit_buffer_pct=intent.no_profit_buffer_pct,
            progress_check_seconds=intent.progress_check_seconds,
            min_progress_r=intent.min_progress_r,
            first_take_profit_r=intent.first_take_profit_r,
            first_take_profit_fraction=intent.first_take_profit_fraction,
            second_take_profit_r=intent.second_take_profit_r,
            second_take_profit_fraction=intent.second_take_profit_fraction,
            profit_protection_min_favorable_r=(
                intent.profit_protection_min_favorable_r
            ),
            profit_protection_drawdown_r=intent.profit_protection_drawdown_r,
            profit_protection_min_current_r=intent.profit_protection_min_current_r,
            best_price=fill_price,
        )

        order = Order(
            order_id=f"paper-{next(self._ids)}",
            symbol=intent.symbol,
            side=side,
            order_type=intent.entry_type,
            quantity=decision.suggested_quantity,
            price=fill_price,
            timestamp=timestamp,
            status="FILLED",
            reason=intent.reason,
        )
        self.orders.append(order)
        return order

    def apply_funding(
        self,
        symbol: str,
        funding_rate: float,
        timestamp: float,
    ) -> dict[str, float | str] | None:
        position = self.portfolio.positions.get(symbol)
        if position is None:
            return None
        if timestamp <= position.last_funding_at:
            return None

        mark_price = self._last_mark_prices.get(symbol, position.entry_price)
        notional = position.quantity * mark_price
        side_multiplier = 1.0 if position.side == PositionSide.LONG else -1.0
        fee = notional * funding_rate * side_multiplier
        self.portfolio.equity -= fee
        self.funding_paid += fee
        position.last_funding_at = timestamp

        event = {
            "symbol": symbol,
            "side": position.side.value,
            "mark_price": mark_price,
            "quantity": position.quantity,
            "notional": notional,
            "funding_rate": funding_rate,
            "fee": fee,
            "timestamp": timestamp,
        }
        self.funding_events.append(event)
        return event

    def mark(self, symbol: str, price: float, timestamp: float) -> dict[str, float | str] | None:
        self._last_mark_prices[symbol] = price
        position = self.portfolio.positions.get(symbol)
        if position is None:
            return None

        self._mark_partial_take_profits(position, price, timestamp)
        if symbol not in self.portfolio.positions:
            return None

        should_close, reason = position.should_close(price, timestamp)
        if not should_close:
            return None

        return self.close_position(
            symbol,
            self._close_fill_price(position, price, reason),
            timestamp,
            reason,
        )

    def consume_partial_closes(self) -> list[dict[str, float | str]]:
        partials = list(self._pending_partial_closes)
        self._pending_partial_closes.clear()
        return partials

    def close_position(
        self,
        symbol: str,
        price: float,
        timestamp: float,
        reason: str,
    ) -> dict[str, float | str] | None:
        position = self.portfolio.positions.get(symbol)
        if position is None:
            return None

        fill_price = self._exit_fill_price(position.side, price, reason)
        pnl = position.unrealized_pnl(fill_price)
        fee = position.quantity * fill_price * self.fee_rate
        self.portfolio.equity += pnl - fee
        self.portfolio.realized_pnl += pnl
        self.portfolio.fees_paid += fee
        del self.portfolio.positions[symbol]

        trade = {
            "symbol": symbol,
            "side": position.side.value,
            "entry_price": position.entry_price,
            "exit_price": fill_price,
            "quantity": position.quantity,
            "pnl": pnl,
            "fee": fee,
            "reason": reason,
            "opened_at": position.opened_at,
            "closed_at": timestamp,
            "held_seconds": max(0.0, timestamp - position.opened_at),
            "best_price": position.best_price,
            "best_favorable_r": position.best_favorable_r(),
            "stop_loss": position.stop_loss,
            "take_profit": position.take_profit,
        }
        self.closed_trades.append(trade)
        self._record_trade_result(pnl - fee)
        return trade

    def _mark_partial_take_profits(
        self,
        position: Position,
        price: float,
        timestamp: float,
    ) -> None:
        if position.initial_risk_per_unit <= 0 or position.quantity <= 0:
            return

        if (
            not position.first_take_profit_done
            and self._target_reached(position, price, position.first_take_profit_r)
        ):
            self._partial_close(
                position,
                self._target_price(position, position.first_take_profit_r),
                timestamp,
                position.first_take_profit_fraction,
                "partial_take_profit_1",
                position.first_take_profit_r,
            )
            position.first_take_profit_done = True
            self._move_stop_to_breakeven(position)

        if position.quantity <= 0:
            self.portfolio.positions.pop(position.symbol, None)
            return

        if (
            not position.second_take_profit_done
            and self._target_reached(position, price, position.second_take_profit_r)
        ):
            self._partial_close(
                position,
                self._target_price(position, position.second_take_profit_r),
                timestamp,
                position.second_take_profit_fraction,
                "partial_take_profit_2",
                position.second_take_profit_r,
            )
            position.second_take_profit_done = True
            self._move_stop_to_breakeven(position)

        if position.quantity <= 0:
            self.portfolio.positions.pop(position.symbol, None)

    def _target_reached(self, position: Position, price: float, target_r: float) -> bool:
        if target_r <= 0:
            return False

        if position.side == PositionSide.LONG:
            target_price = position.entry_price + position.initial_risk_per_unit * target_r
            return price >= target_price

        target_price = position.entry_price - position.initial_risk_per_unit * target_r
        return price <= target_price

    def _target_price(self, position: Position, target_r: float) -> float:
        if position.side == PositionSide.LONG:
            return position.entry_price + position.initial_risk_per_unit * target_r
        return position.entry_price - position.initial_risk_per_unit * target_r

    def _close_fill_price(self, position: Position, price: float, reason: str) -> float:
        if reason == "stop_loss":
            gap_rate = self.stop_gap_bps / 10_000.0
            if position.side == PositionSide.LONG:
                return position.stop_loss * (1 - gap_rate)
            return position.stop_loss * (1 + gap_rate)
        if reason == "take_profit":
            return position.take_profit
        return price

    def _partial_close(
        self,
        position: Position,
        price: float,
        timestamp: float,
        fraction: float,
        reason: str,
        target_r: float,
    ) -> dict[str, float | str] | None:
        if fraction <= 0:
            return None

        quantity = min(position.quantity, position.initial_quantity * fraction)
        if quantity <= 0:
            return None

        fill_price = self._exit_fill_price(position.side, price, reason)
        if position.side == PositionSide.LONG:
            pnl = (fill_price - position.entry_price) * quantity
        else:
            pnl = (position.entry_price - fill_price) * quantity

        fee = quantity * fill_price * self.fee_rate
        self.portfolio.equity += pnl - fee
        self.portfolio.realized_pnl += pnl
        self.portfolio.fees_paid += fee
        position.quantity -= quantity

        trade = {
            "symbol": position.symbol,
            "side": position.side.value,
            "entry_price": position.entry_price,
            "exit_price": fill_price,
            "quantity": quantity,
            "pnl": pnl,
            "fee": fee,
            "reason": reason,
            "target_r": target_r,
            "remaining_quantity": max(position.quantity, 0.0),
            "timestamp": timestamp,
            "stop_loss": position.stop_loss,
            "take_profit": position.take_profit,
        }
        self.partial_closes.append(trade)
        self._pending_partial_closes.append(trade)
        return trade

    def _record_trade_result(self, net_pnl: float) -> None:
        self.portfolio.recent_trade_results.append(float(net_pnl))
        if len(self.portfolio.recent_trade_results) > 8:
            del self.portfolio.recent_trade_results[:-8]

    def _entry_fill_price(self, side: PositionSide, price: float) -> float:
        slippage_rate = self.taker_slippage_bps / 10_000.0
        if side == PositionSide.LONG:
            return price * (1 + slippage_rate)
        return price * (1 - slippage_rate)

    def _exit_fill_price(self, side: PositionSide, price: float, reason: str) -> float:
        slippage_bps = (
            self.maker_slippage_bps
            if reason in {"take_profit", "partial_take_profit_1", "partial_take_profit_2"}
            else self.taker_slippage_bps
        )
        slippage_rate = slippage_bps / 10_000.0
        if side == PositionSide.LONG:
            return price * (1 - slippage_rate)
        return price * (1 + slippage_rate)

    def _move_stop_to_breakeven(self, position: Position) -> None:
        if position.side == PositionSide.LONG:
            breakeven_stop = position.entry_price * (1 + position.breakeven_buffer_pct)
            position.stop_loss = max(position.stop_loss, breakeven_stop)
        else:
            breakeven_stop = position.entry_price * (1 - position.breakeven_buffer_pct)
            position.stop_loss = min(position.stop_loss, breakeven_stop)
