import unittest

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, OrderType, TradeAction, TradeIntent
from bitchange.strategy.market_regime import MarketRegimeContext, MarketRegimeGuard


class MarketRegimeGuardTest(unittest.TestCase):
    def test_blocks_entry_in_broad_trap_regime(self) -> None:
        guard = MarketRegimeGuard(
            StrategyConfig(
                market_regime_guard_enabled=True,
                regime_block_score=0.50,
                regime_defensive_score=0.30,
                regime_trap_ratio_threshold=0.30,
            )
        )

        adjusted, snapshot = guard.apply(
            self._intent(TradeAction.OPEN_LONG, score=72.0),
            self._features(),
            MarketRegimeContext(
                symbols=10,
                breadth_score=-0.80,
                positive_ratio=0.10,
                weighted_return=-0.05,
                avg_efficiency=0.04,
                turbulence_score=0.90,
                trap_ratio=0.60,
                avg_drawdown=0.35,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.state, "BLOCKED")
        self.assertIn("market regime blocked", adjusted.reason)

    def test_reduces_risk_in_defensive_regime(self) -> None:
        guard = MarketRegimeGuard(
            StrategyConfig(
                market_regime_guard_enabled=True,
                regime_defensive_score=0.25,
                regime_block_score=0.90,
                regime_min_risk_multiplier=0.40,
            )
        )

        adjusted, snapshot = guard.apply(
            self._intent(TradeAction.OPEN_SHORT, score=86.0),
            self._features(),
            MarketRegimeContext(
                symbols=10,
                breadth_score=0.45,
                positive_ratio=0.75,
                weighted_return=0.03,
                avg_efficiency=0.08,
                turbulence_score=0.65,
                trap_ratio=0.20,
                avg_drawdown=0.15,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_SHORT)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.state, "DEFENSIVE")
        self.assertLess(adjusted.risk_fraction, 0.01)

    def test_hard_blocks_long_when_breadth_is_against_direction(self) -> None:
        guard = MarketRegimeGuard(
            StrategyConfig(
                market_regime_guard_enabled=True,
                regime_hard_block_direction_enabled=True,
                regime_direction_block_min_breadth=0.08,
                regime_defensive_score=0.90,
                regime_block_score=0.99,
            )
        )

        adjusted, snapshot = guard.apply(
            self._intent(TradeAction.OPEN_LONG, score=86.0),
            self._features(),
            MarketRegimeContext(
                symbols=12,
                breadth_score=-0.12,
                positive_ratio=0.40,
                weighted_return=-0.01,
                avg_efficiency=0.50,
                turbulence_score=0.20,
                trap_ratio=0.10,
                avg_drawdown=0.02,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.block_direction, "long")
        self.assertIn("broad market breadth is against long", adjusted.reason)

    def test_hard_blocks_long_when_major_market_is_falling(self) -> None:
        guard = MarketRegimeGuard(
            StrategyConfig(
                market_regime_guard_enabled=True,
                regime_hard_block_direction_enabled=True,
                regime_major_trend_block_long_below=-0.003,
                regime_defensive_score=0.90,
                regime_block_score=0.99,
            )
        )

        adjusted, snapshot = guard.apply(
            self._intent(TradeAction.OPEN_LONG, score=98.0),
            self._features(),
            MarketRegimeContext(
                symbols=15,
                breadth_score=0.15,
                positive_ratio=0.60,
                weighted_return=0.01,
                major_breadth_score=-0.60,
                major_positive_ratio=0.0,
                major_weighted_return=-0.004,
                avg_efficiency=0.60,
                turbulence_score=0.20,
                trap_ratio=0.10,
                avg_drawdown=0.01,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.major_block_direction, "long")
        self.assertIn("major-market trend is against long", adjusted.reason)

    def _intent(self, action: TradeAction, score: float) -> TradeIntent:
        return TradeIntent(
            action=action,
            symbol="TESTUSDT",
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

    def _features(self) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            base_exchange="BINANCE",
            mid_price=1.0,
            return_1=0.001,
            return_3=0.004,
            return_10=0.010,
            ewma_volatility=0.004,
            order_book_imbalance=0.0,
            cross_exchange_spread=0.0,
            max_spread_pct=0.0005,
            market_regime="trend",
            trend_strength=0.70,
            trend_quality=0.60,
            whipsaw_score=0.30,
            range_position=0.55,
        )


if __name__ == "__main__":
    unittest.main()
