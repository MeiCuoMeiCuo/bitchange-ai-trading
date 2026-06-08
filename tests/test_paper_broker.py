import unittest

from bitchange.core.types import (
    OrderType,
    PortfolioState,
    RiskDecision,
    TradeAction,
    TradeIntent,
)
from bitchange.execution.paper import PaperBroker


class PaperBrokerTest(unittest.TestCase):
    def test_closes_on_take_profit(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        order = broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.mark("SOLUSDT", price=102.0, timestamp=2.0)

        self.assertIsNotNone(order)
        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "take_profit")
        self.assertEqual(closed["opened_at"], 1.0)
        self.assertEqual(closed["closed_at"], 2.0)
        self.assertEqual(closed["held_seconds"], 1.0)
        self.assertGreaterEqual(closed["best_favorable_r"], 2.0)
        self.assertEqual(portfolio.realized_pnl, 20.0)

    def test_stop_loss_fills_through_stop_price_when_poll_gaps_through(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
            stop_gap_bps=8.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.mark("SOLUSDT", price=95.0, timestamp=31.0)

        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "stop_loss")
        self.assertAlmostEqual(closed["exit_price"], 98.9208)
        self.assertAlmostEqual(portfolio.realized_pnl, -10.792)

    def test_short_stop_loss_fills_through_stop_price(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
            stop_gap_bps=8.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_SHORT,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.mark("SOLUSDT", price=105.0, timestamp=31.0)

        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "stop_loss")
        self.assertAlmostEqual(closed["exit_price"], 101.0808)
        self.assertAlmostEqual(portfolio.realized_pnl, -10.808)

    def test_applies_adverse_taker_slippage_on_entry_and_market_exit(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=10.0,
            maker_slippage_bps=2.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        order = broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.close_position("SOLUSDT", price=101.0, timestamp=2.0, reason="manual")

        self.assertIsNotNone(order)
        self.assertAlmostEqual(order.price, 100.1)
        self.assertIsNotNone(closed)
        self.assertAlmostEqual(closed["exit_price"], 100.899)
        self.assertAlmostEqual(closed["pnl"], 7.99)

    def test_take_profit_uses_maker_slippage(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=10.0,
            maker_slippage_bps=2.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        order = broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.mark("SOLUSDT", price=102.102, timestamp=2.0)

        self.assertIsNotNone(order)
        self.assertAlmostEqual(order.price, 100.1)
        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "take_profit")
        self.assertAlmostEqual(closed["exit_price"], 102.0815796)
        self.assertAlmostEqual(closed["pnl"], 19.815796)

    def test_legacy_slippage_rate_is_converted_to_bps(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(portfolio, fee_rate=0.0, slippage_rate=0.001)
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        order = broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.close_position("SOLUSDT", price=101.0, timestamp=2.0, reason="manual")

        self.assertIsNotNone(order)
        self.assertAlmostEqual(order.price, 100.1)
        self.assertIsNotNone(closed)
        self.assertAlmostEqual(closed["exit_price"], 100.899)

    def test_apply_funding_deducts_long_fee_once(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=3600,
            reason="test",
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        funding_event = broker.apply_funding(
            "SOLUSDT",
            funding_rate=0.0001,
            timestamp=8 * 60 * 60,
        )
        duplicate_event = broker.apply_funding(
            "SOLUSDT",
            funding_rate=0.0001,
            timestamp=8 * 60 * 60,
        )

        self.assertIsNotNone(funding_event)
        self.assertAlmostEqual(funding_event["notional"], 1000.0)
        self.assertAlmostEqual(funding_event["fee"], 0.1)
        self.assertAlmostEqual(portfolio.equity, 9999.9)
        self.assertAlmostEqual(broker.funding_paid, 0.1)
        self.assertEqual(portfolio.positions["SOLUSDT"].last_funding_at, 8 * 60 * 60)
        self.assertIsNone(duplicate_event)
        self.assertEqual(len(broker.funding_events), 1)

    def test_moves_stop_to_breakeven_after_favorable_move(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.05,
            max_hold_seconds=3600,
            reason="test",
            breakeven_after_r=0.8,
            breakeven_buffer_pct=0.001,
            trailing_after_r=0.0,
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        broker.mark("SOLUSDT", price=101.0, timestamp=2.0)
        position = portfolio.positions["SOLUSDT"]

        self.assertAlmostEqual(position.stop_loss, 100.1)

    def test_no_profit_timeout_closes_position(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.05,
            max_hold_seconds=3600,
            reason="test",
            exit_if_no_profit_after_seconds=60,
            no_profit_buffer_pct=0.001,
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.mark("SOLUSDT", price=100.05, timestamp=62.0)

        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "no_profit_timeout")

    def test_progress_timeout_closes_stalled_position(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.05,
            max_hold_seconds=3600,
            reason="test",
            progress_check_seconds=60,
            min_progress_r=0.45,
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        broker.mark("SOLUSDT", price=100.30, timestamp=20.0)
        closed = broker.mark("SOLUSDT", price=100.10, timestamp=62.0)

        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "trend_stalled_timeout")

    def test_partial_take_profit_reduces_position_and_keeps_runner(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.08,
            max_hold_seconds=3600,
            reason="test",
            breakeven_buffer_pct=0.001,
            first_take_profit_r=1.2,
            first_take_profit_fraction=0.4,
            second_take_profit_r=2.5,
            second_take_profit_fraction=0.3,
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        closed = broker.mark("SOLUSDT", price=101.2, timestamp=2.0)
        partials = broker.consume_partial_closes()

        self.assertIsNone(closed)
        self.assertEqual(len(partials), 1)
        self.assertEqual(partials[0]["reason"], "partial_take_profit_1")
        self.assertAlmostEqual(portfolio.positions["SOLUSDT"].quantity, 6.0)
        self.assertAlmostEqual(portfolio.positions["SOLUSDT"].stop_loss, 100.1)

        broker.mark("SOLUSDT", price=102.5, timestamp=3.0)
        partials = broker.consume_partial_closes()

        self.assertEqual(len(partials), 1)
        self.assertEqual(partials[0]["reason"], "partial_take_profit_2")
        self.assertAlmostEqual(portfolio.positions["SOLUSDT"].quantity, 3.0)

        closed = broker.mark("SOLUSDT", price=108.0, timestamp=4.0)

        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "take_profit")
        self.assertAlmostEqual(closed["quantity"], 3.0)

    def test_profit_protection_exits_when_winner_rolls_over(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        broker = PaperBroker(
            portfolio,
            fee_rate=0.0,
            taker_slippage_bps=0.0,
            maker_slippage_bps=0.0,
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_SHORT,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.08,
            max_hold_seconds=3600,
            reason="test",
            profit_protection_min_favorable_r=0.8,
            profit_protection_drawdown_r=0.45,
            profit_protection_min_current_r=0.25,
        )
        decision = RiskDecision(
            allowed=True,
            reason="ok",
            intent=intent,
            suggested_quantity=10.0,
            estimated_margin=500.0,
            estimated_loss=10.0,
        )

        broker.execute(decision, price=100.0, timestamp=1.0)
        broker.mark("SOLUSDT", price=99.0, timestamp=2.0)
        closed = broker.mark("SOLUSDT", price=99.55, timestamp=3.0)

        self.assertIsNotNone(closed)
        self.assertEqual(closed["reason"], "profit_protection_exit")
        self.assertGreater(closed["pnl"], 0.0)


if __name__ == "__main__":
    unittest.main()
