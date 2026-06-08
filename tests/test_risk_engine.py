import unittest

from bitchange.core.types import (
    OrderType,
    PortfolioState,
    Position,
    PositionSide,
    RiskConfig,
    TradeAction,
    TradeIntent,
)
from bitchange.risk.engine import RiskEngine


class RiskEngineTest(unittest.TestCase):
    def test_caps_leverage_and_sizes_position(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        engine = RiskEngine(RiskConfig(max_leverage=5, max_risk_per_trade_fraction=0.005))
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=20,
            risk_fraction=0.02,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertTrue(decision.allowed)
        self.assertIsNotNone(decision.intent)
        self.assertEqual(decision.intent.leverage, 5)
        self.assertEqual(decision.intent.risk_fraction, 0.005)
        self.assertLessEqual(round(decision.estimated_loss, 2), 50.05)

    def test_rejects_low_confidence(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        engine = RiskEngine(RiskConfig(min_confidence=0.55))
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.2,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.002,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertFalse(decision.allowed)
        self.assertIn("Confidence", decision.reason)

    def test_kelly_sizes_calibrated_gbm_signal(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.005,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=1.0,
                use_kelly=True,
                kelly_fraction=0.25,
                max_kelly_risk_per_trade=0.015,
                max_correlated_notional_fraction=10.0,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.75,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
            prediction_model="gbm",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertTrue(decision.allowed)
        self.assertIsNotNone(decision.intent)
        self.assertEqual(decision.intent.risk_fraction, 0.015)
        self.assertAlmostEqual(decision.estimated_loss, 150.0)

    def test_kelly_does_not_depend_on_reason_text(self) -> None:
        portfolio = PortfolioState(starting_equity=10_000.0, equity=10_000.0)
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.005,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=1.0,
                use_kelly=True,
                max_correlated_notional_fraction=10.0,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.75,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.005,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="model=gbm; plain text should not control sizing",
            prediction_model="simple",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertTrue(decision.allowed)
        self.assertIsNotNone(decision.intent)
        self.assertEqual(decision.intent.risk_fraction, 0.005)
        self.assertAlmostEqual(decision.estimated_loss, 50.0)

    def test_high_score_signal_scales_up_to_minimum_margin_floor(self) -> None:
        portfolio = PortfolioState(starting_equity=135.0, equity=135.0)
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.026,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=1.0,
                min_margin_usdt_per_trade=8.0,
                min_margin_opportunity_score=72.0,
                max_correlated_notional_fraction=10.0,
                use_kelly=False,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.004,
            stop_loss_pct=0.026,
            take_profit_pct=0.10,
            max_hold_seconds=300,
            reason="test",
            opportunity_score=80.0,
            opportunity_tier="A",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.estimated_margin, 8.0)
        self.assertLessEqual(decision.estimated_loss, 135.0 * 0.026 * 1.001)
        self.assertIn("minimum margin floor", decision.reason)

    def test_minimum_margin_floor_respects_risk_limit(self) -> None:
        portfolio = PortfolioState(starting_equity=135.0, equity=135.0)
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.026,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=1.0,
                min_margin_usdt_per_trade=20.0,
                min_margin_opportunity_score=72.0,
                max_correlated_notional_fraction=10.0,
                use_kelly=False,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.004,
            stop_loss_pct=0.08,
            take_profit_pct=0.20,
            max_hold_seconds=300,
            reason="test",
            opportunity_score=90.0,
            opportunity_tier="A",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.estimated_margin, 135.0 * 0.026 / (5 * 0.08))
        self.assertLess(decision.estimated_margin, 20.0)
        self.assertLessEqual(decision.estimated_loss, 135.0 * 0.026 * 1.001)

    def test_minimum_margin_floor_can_scale_with_account_equity(self) -> None:
        portfolio = PortfolioState(starting_equity=170.0, equity=170.0)
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.034,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=1.0,
                min_margin_usdt_per_trade=18.0,
                min_margin_fraction_per_trade=0.14,
                min_margin_opportunity_score=78.0,
                max_correlated_notional_fraction=10.0,
                use_kelly=False,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.82,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.004,
            stop_loss_pct=0.026,
            take_profit_pct=0.10,
            max_hold_seconds=300,
            reason="test",
            opportunity_score=82.0,
            opportunity_tier="A",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.estimated_margin, 170.0 * 0.14)
        self.assertLessEqual(decision.estimated_loss, 170.0 * 0.034 * 1.001)

    def test_blocks_high_score_trade_if_portfolio_caps_shrink_below_minimum_margin(self) -> None:
        portfolio = PortfolioState(starting_equity=100.0, equity=100.0)
        portfolio.positions["ETHUSDT"] = Position(
            symbol="ETHUSDT",
            side=PositionSide.SHORT,
            quantity=200.0,
            initial_quantity=200.0,
            entry_price=1.0,
            leverage=5,
            opened_at=0.0,
            stop_loss=1.1,
            take_profit=0.8,
            max_hold_seconds=300,
            initial_risk_per_unit=0.1,
        )
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.026,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=0.41,
                min_margin_usdt_per_trade=8.0,
                min_margin_opportunity_score=72.0,
                max_correlated_notional_fraction=10.0,
                use_kelly=False,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_SHORT,
            symbol="CHZUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.026,
            stop_loss_pct=0.026,
            take_profit_pct=0.10,
            max_hold_seconds=300,
            reason="test",
            opportunity_score=82.0,
            opportunity_tier="A",
        )

        decision = engine.evaluate(intent, portfolio, current_price=0.03)

        self.assertFalse(decision.allowed)
        self.assertIn("below minimum", decision.reason)

    def test_scales_correlated_notional_exposure(self) -> None:
        portfolio = PortfolioState(starting_equity=1_000.0, equity=1_000.0)
        portfolio.positions["ETHUSDT"] = Position(
            symbol="ETHUSDT",
            side=PositionSide.LONG,
            quantity=2.0,
            initial_quantity=2.0,
            entry_price=200.0,
            leverage=5,
            opened_at=0.0,
            stop_loss=190.0,
            take_profit=240.0,
            max_hold_seconds=300,
            initial_risk_per_unit=10.0,
        )
        portfolio.corr_matrix = {"SOLUSDT": {"ETHUSDT": 0.8}}
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.02,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=1.0,
                max_correlated_notional_fraction=0.5,
                use_kelly=False,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.02,
            stop_loss_pct=0.10,
            take_profit_pct=0.20,
            max_hold_seconds=300,
            reason="test",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0)

        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.suggested_quantity, 1.0)
        self.assertAlmostEqual(decision.estimated_loss, 10.0)
        self.assertIn("correlated notional cap", decision.reason)

    def test_loss_cooldown_halves_risk_fraction(self) -> None:
        portfolio = PortfolioState(
            starting_equity=10_000.0,
            equity=10_000.0,
            recent_trade_results=[-1.0, -2.0, -3.0, -4.0],
        )
        engine = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.01,
                max_margin_fraction_per_trade=1.0,
                max_total_margin_fraction=1.0,
                cooldown_after_losses_seconds=14_400,
                use_kelly=False,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="SOLUSDT",
            confidence=0.8,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.01,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )

        decision = engine.evaluate(intent, portfolio, current_price=100.0, timestamp=100.0)

        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.intent.risk_fraction, 0.005)
        self.assertEqual(portfolio.cooldown_until, 14_500.0)
        self.assertIn("loss cooldown", decision.reason)


if __name__ == "__main__":
    unittest.main()
