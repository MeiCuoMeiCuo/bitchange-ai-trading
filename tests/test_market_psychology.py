import unittest

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, OrderType, TradeAction, TradeIntent
from bitchange.strategy.market_psychology import (
    MarketPsychologyContext,
    MarketPsychologyFilter,
)


class MarketPsychologyFilterTest(unittest.TestCase):
    def test_blocks_late_long_into_volume_wick_sweep(self) -> None:
        filt = MarketPsychologyFilter(
            StrategyConfig(
                market_psychology_enabled=True,
                psychology_block_danger_score=0.65,
                psychology_reduce_danger_score=0.40,
                psychology_wick_reversal_ratio=0.35,
                psychology_volume_spike_multiplier=1.8,
            )
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_LONG, score=72.0),
            self._features(
                return_1=0.012,
                return_10=0.030,
                range_position=0.96,
                trend_quality=0.42,
                whipsaw_score=0.66,
            ),
            MarketPsychologyContext(
                open_price=1.00,
                high_price=1.12,
                low_price=0.99,
                close_price=1.04,
                quote_volume=4_000_000.0,
                avg_quote_volume=1_000_000.0,
                recent_high=1.08,
                recent_low=0.96,
                market_breadth_score=-0.35,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertGreaterEqual(snapshot.wick_trap_score, 0.70)
        self.assertIn("market psychology blocked", adjusted.reason)

    def test_reduces_risk_on_late_chase_without_hard_trap(self) -> None:
        filt = MarketPsychologyFilter(
            StrategyConfig(
                market_psychology_enabled=True,
                psychology_block_danger_score=0.80,
                psychology_reduce_danger_score=0.20,
                psychology_min_risk_multiplier=0.40,
            )
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_SHORT, score=76.0),
            self._features(
                return_1=-0.005,
                return_10=-0.024,
                range_position=0.03,
                trend_quality=0.48,
                whipsaw_score=0.60,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_SHORT)
        self.assertIsNotNone(snapshot)
        self.assertLess(adjusted.risk_fraction, 0.01)
        self.assertIn("market psychology reduced risk", adjusted.reason)

    def test_allows_clean_trend_with_low_danger(self) -> None:
        filt = MarketPsychologyFilter(
            StrategyConfig(market_psychology_enabled=True)
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_LONG, score=88.0),
            self._features(
                return_1=0.002,
                return_10=0.010,
                range_position=0.62,
                trend_strength=0.86,
                trend_quality=0.74,
                whipsaw_score=0.20,
            ),
            MarketPsychologyContext(
                open_price=1.00,
                high_price=1.03,
                low_price=0.99,
                close_price=1.02,
                quote_volume=1_100_000.0,
                avg_quote_volume=1_000_000.0,
                recent_high=1.04,
                recent_low=0.94,
                market_breadth_score=0.20,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)
        self.assertIsNotNone(snapshot)
        self.assertLess(snapshot.danger_score, 0.30)

    def _intent(self, action: TradeAction, score: float) -> TradeIntent:
        return TradeIntent(
            action=action,
            symbol="LABUSDT",
            confidence=0.78,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.01,
            stop_loss_pct=0.012,
            take_profit_pct=0.084,
            max_hold_seconds=7200,
            reason="test",
            opportunity_score=score,
            opportunity_tier="B",
        )

    def _features(
        self,
        return_1: float = 0.001,
        return_10: float = 0.010,
        range_position: float = 0.55,
        trend_strength: float = 0.70,
        trend_quality: float = 0.65,
        whipsaw_score: float = 0.25,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="LABUSDT",
            timestamp=1.0,
            base_exchange="BINANCE",
            mid_price=1.0,
            return_1=return_1,
            return_3=return_10 / 2,
            return_10=return_10,
            ewma_volatility=0.004,
            order_book_imbalance=0.0,
            cross_exchange_spread=0.0,
            max_spread_pct=0.0005,
            market_regime="trend",
            trend_strength=trend_strength,
            trend_quality=trend_quality,
            whipsaw_score=whipsaw_score,
            range_position=range_position,
        )


if __name__ == "__main__":
    unittest.main()
