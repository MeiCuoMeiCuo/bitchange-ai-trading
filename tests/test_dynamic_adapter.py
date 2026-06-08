import unittest
from dataclasses import replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, OrderType, PortfolioState, TradeAction, TradeIntent
from bitchange.strategy.dynamic import DynamicTradeAdapter


class DynamicTradeAdapterTest(unittest.TestCase):
    def test_blocks_entry_below_dynamic_score(self) -> None:
        adapter = DynamicTradeAdapter(
            StrategyConfig(
                dynamic_parameters_enabled=True,
                opportunity_scoring_enabled=True,
                min_opportunity_score=64.0,
                dynamic_chop_score_add=8.0,
            ),
            fee_rate=0.0004,
            slippage_rate=0.0005,
        )

        adjusted = adapter.apply(
            self._intent(score=65.0),
            self._features(whipsaw_score=0.82),
            PortfolioState(starting_equity=1000.0, equity=1000.0),
            {},
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIn("Dynamic quality gate", adjusted.reason)

    def test_high_vol_scalp_uses_lower_dynamic_score_floor(self) -> None:
        adapter = DynamicTradeAdapter(
            StrategyConfig(
                dynamic_parameters_enabled=True,
                opportunity_scoring_enabled=True,
                min_opportunity_score=74.0,
                dynamic_chop_score_add=8.0,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_opportunity_score=64.0,
            ),
            fee_rate=0.0004,
            slippage_rate=0.0005,
        )

        adjusted = adapter.apply(
            replace(self._intent(score=65.0), created_by="high_vol_scalp"),
            self._features(whipsaw_score=0.82),
            PortfolioState(starting_equity=1000.0, equity=1000.0),
            {},
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)

    def test_scales_risk_after_account_drawdown(self) -> None:
        adapter = DynamicTradeAdapter(
            StrategyConfig(
                dynamic_parameters_enabled=True,
                account_drawdown_soft_pct=0.03,
                account_drawdown_hard_pct=0.06,
                account_drawdown_min_risk_multiplier=0.40,
            ),
            fee_rate=0.0004,
            slippage_rate=0.0005,
        )

        adjusted = adapter.apply(
            self._intent(score=80.0),
            self._features(),
            PortfolioState(starting_equity=1000.0, equity=960.0),
            {},
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)
        self.assertLess(adjusted.risk_fraction, 0.01)
        self.assertIn("dynamic risk multiplier", adjusted.reason)

    def _intent(self, score: float) -> TradeIntent:
        return TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="LABUSDT",
            confidence=0.82,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.01,
            stop_loss_pct=0.012,
            take_profit_pct=0.072,
            max_hold_seconds=3600,
            reason="test",
            opportunity_score=score,
            opportunity_tier="B",
        )

    def _features(self, whipsaw_score: float = 0.20) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="LABUSDT",
            timestamp=1.0,
            base_exchange="BINANCE",
            mid_price=1.0,
            return_1=0.001,
            return_3=0.004,
            return_10=0.010,
            ewma_volatility=0.004,
            order_book_imbalance=0.1,
            cross_exchange_spread=0.0,
            max_spread_pct=0.0005,
            market_regime="trend",
            trend_strength=0.82,
            trend_quality=0.70,
            whipsaw_score=whipsaw_score,
            range_position=0.55,
        )


if __name__ == "__main__":
    unittest.main()
