import unittest

from bitchange.core.config import StrategyConfig
from bitchange.core.types import OrderType, TradeAction, TradeIntent
from bitchange.strategy.variant_allocator import VariantAllocator


class VariantAllocatorTest(unittest.TestCase):
    def test_reduces_risk_after_weak_recent_edge(self) -> None:
        allocator = VariantAllocator(
            StrategyConfig(
                variant_allocator_enabled=True,
                variant_allocator_min_trades=4,
                variant_allocator_lookback_trades=4,
                variant_allocator_min_net_pnl=0.0,
                variant_allocator_min_win_rate=0.25,
                variant_allocator_min_risk_multiplier=0.40,
                variant_allocator_block_loss_streak=10,
            )
        )

        adjusted, snapshot = allocator.apply(
            self._intent(score=74.0),
            [
                self._trade(-4.0),
                self._trade(2.0),
                self._trade(-3.0),
                self._trade(-2.0),
            ],
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)
        self.assertIsNotNone(snapshot)
        self.assertLess(adjusted.risk_fraction, 0.01)
        self.assertIn("variant allocator risk multiplier", adjusted.reason)

    def test_blocks_after_loss_streak_without_strong_signal(self) -> None:
        allocator = VariantAllocator(
            StrategyConfig(
                variant_allocator_enabled=True,
                variant_allocator_min_trades=4,
                variant_allocator_lookback_trades=5,
                variant_allocator_block_loss_streak=4,
                variant_allocator_strong_signal_score=90.0,
            )
        )

        adjusted, snapshot = allocator.apply(
            self._intent(score=78.0),
            [
                self._trade(-1.0),
                self._trade(-2.0),
                self._trade(-3.0),
                self._trade(-4.0),
            ],
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertTrue(snapshot.blocked)

    def _intent(self, score: float) -> TradeIntent:
        return TradeIntent(
            action=TradeAction.OPEN_LONG,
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

    def _trade(self, net: float) -> dict[str, float]:
        return {"pnl": net, "fee": 0.0}


if __name__ == "__main__":
    unittest.main()
