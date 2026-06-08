import unittest

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.strategy.market_events import MarketEventFilter


class MarketEventFilterTest(unittest.TestCase):
    def test_blocks_late_long_when_flow_and_oi_do_not_confirm(self) -> None:
        filt = MarketEventFilter(
            StrategyConfig(
                market_event_filter_enabled=True,
                event_block_trap_score=0.55,
                event_reduce_trap_score=0.35,
                event_min_confirmation_score=0.58,
            )
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_LONG, score=82.0),
            self._features(
                return_1=-0.010,
                return_3=-0.006,
                return_10=0.036,
                range_position=0.98,
                trend_strength=0.62,
                trend_quality=0.34,
                whipsaw_score=0.76,
                order_book_imbalance=-0.48,
            ),
            DerivativesSnapshot(
                symbol="LABUSDT",
                timestamp=1.0,
                open_interest_change_pct=-0.006,
                funding_rate=0.0030,
                global_long_short_ratio=2.85,
                taker_buy_sell_ratio=0.84,
                liquidation_imbalance=-0.55,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.phase, "trap_or_exhaustion")
        self.assertIn("market event blocked weak rebound long", adjusted.reason)

    def test_allows_confirmed_continuation(self) -> None:
        filt = MarketEventFilter(
            StrategyConfig(
                market_event_filter_enabled=True,
                event_min_confirmation_score=0.58,
                event_block_trap_score=0.65,
            )
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_LONG, score=88.0),
            self._features(
                return_1=0.003,
                return_3=0.009,
                return_10=0.018,
                range_position=0.64,
                trend_strength=0.88,
                trend_quality=0.78,
                whipsaw_score=0.18,
                order_book_imbalance=0.32,
            ),
            DerivativesSnapshot(
                symbol="LABUSDT",
                timestamp=1.0,
                open_interest_change_pct=0.009,
                funding_rate=0.0002,
                global_long_short_ratio=1.15,
                taker_buy_sell_ratio=1.18,
                liquidation_imbalance=0.42,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)
        self.assertIsNotNone(snapshot)
        self.assertIn(snapshot.phase, {"confirmed_continuation", "normal_continuation"})
        self.assertIn("market event ok", adjusted.reason)

    def test_blocks_late_long_when_taker_fades_and_oi_is_weak(self) -> None:
        filt = MarketEventFilter(
            StrategyConfig(
                market_event_filter_enabled=True,
                event_min_confirmation_score=0.60,
                event_block_trap_score=0.62,
                event_reduce_trap_score=0.38,
                event_late_move_return_10=0.012,
                event_min_oi_change_for_continuation=0.0025,
                event_taker_pressure_threshold=0.035,
            )
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_LONG, score=72.0),
            self._features(
                return_1=0.0005,
                return_3=0.0124,
                return_10=0.0141,
                range_position=1.0,
                trend_strength=0.84,
                trend_quality=0.59,
                whipsaw_score=0.39,
                order_book_imbalance=0.22,
            ),
            DerivativesSnapshot(
                symbol="PORTALUSDT",
                timestamp=1.0,
                open_interest_change_pct=-0.0236,
                funding_rate=-0.0007,
                global_long_short_ratio=1.11,
                top_trader_position_ratio=1.40,
                taker_buy_sell_ratio=0.90,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertIn("weak rebound long", adjusted.reason)
        self.assertGreater(snapshot.taker_against_score, 0.0)
        self.assertGreaterEqual(snapshot.oi_weak_score, 0.45)

    def test_reduces_risk_for_dirty_but_confirmed_momentum(self) -> None:
        filt = MarketEventFilter(
            StrategyConfig(
                market_event_filter_enabled=True,
                event_block_trap_score=0.90,
                event_reduce_trap_score=0.12,
                event_min_confirmation_score=0.48,
                event_min_risk_multiplier=0.30,
            )
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_SHORT, score=86.0),
            self._features(
                return_1=-0.003,
                return_3=-0.008,
                return_10=-0.021,
                range_position=0.05,
                trend_strength=0.84,
                trend_quality=0.66,
                whipsaw_score=0.30,
                order_book_imbalance=0.22,
            ),
            DerivativesSnapshot(
                symbol="LABUSDT",
                timestamp=1.0,
                open_interest_change_pct=0.003,
                funding_rate=-0.0010,
                global_long_short_ratio=0.70,
                taker_buy_sell_ratio=0.90,
                liquidation_imbalance=-0.10,
            ),
        )

        self.assertEqual(adjusted.action, TradeAction.OPEN_SHORT)
        self.assertIsNotNone(snapshot)
        self.assertLess(adjusted.risk_fraction, 0.01)
        self.assertIn("market event reduced risk", adjusted.reason)

    def test_blocks_thin_confirmation_without_derivatives_support(self) -> None:
        filt = MarketEventFilter(
            StrategyConfig(
                market_event_filter_enabled=True,
                event_min_confirmation_score=0.70,
            )
        )

        adjusted, snapshot = filt.apply(
            self._intent(TradeAction.OPEN_LONG, score=76.0),
            self._features(
                return_1=0.001,
                return_3=0.001,
                return_10=0.003,
                trend_strength=0.45,
                trend_quality=0.46,
                whipsaw_score=0.55,
                order_book_imbalance=-0.05,
            ),
            None,
        )

        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertIn("weak continuation", adjusted.reason)

    def _intent(self, action: TradeAction, score: float) -> TradeIntent:
        return TradeIntent(
            action=action,
            symbol="LABUSDT",
            confidence=0.78,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.01,
            stop_loss_pct=0.012,
            take_profit_pct=0.096,
            max_hold_seconds=7200,
            reason="test",
            opportunity_score=score,
            opportunity_tier="B",
        )

    def _features(
        self,
        return_1: float = 0.001,
        return_3: float = 0.004,
        return_10: float = 0.010,
        range_position: float = 0.55,
        trend_strength: float = 0.70,
        trend_quality: float = 0.65,
        whipsaw_score: float = 0.25,
        order_book_imbalance: float = 0.0,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="LABUSDT",
            timestamp=1.0,
            base_exchange="BINANCE",
            mid_price=1.0,
            return_1=return_1,
            return_3=return_3,
            return_10=return_10,
            ewma_volatility=0.004,
            order_book_imbalance=order_book_imbalance,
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
