import unittest
from dataclasses import replace

from bitchange.core.config import DerivativesConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.strategy.derivatives_filter import DerivativesSignalFilter


def intent(action=TradeAction.OPEN_LONG, confidence=0.70):
    return TradeIntent(
        action=action,
        symbol="TESTUSDT",
        confidence=confidence,
        entry_type=OrderType.LIMIT,
        leverage=3,
        risk_fraction=0.004,
        stop_loss_pct=0.01,
        take_profit_pct=0.06,
        max_hold_seconds=3600,
        reason="test",
    )


def features():
    return FeatureSnapshot(
        symbol="TESTUSDT",
        timestamp=1.0,
        base_exchange="BINANCE",
        mid_price=100.0,
        return_1=0.001,
        return_3=0.002,
        return_10=0.006,
        trend_strength=0.72,
        trend_quality=0.70,
        whipsaw_score=0.20,
        range_position=0.82,
        ewma_volatility=0.001,
        order_book_imbalance=0.2,
        cross_exchange_spread=0.0,
        max_spread_pct=0.0002,
        market_regime="trend",
    )


class DerivativesSignalFilterTest(unittest.TestCase):
    def test_blocks_long_when_taker_flow_does_not_confirm(self) -> None:
        filt = DerivativesSignalFilter(DerivativesConfig(enabled=True))
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            taker_buy_sell_ratio=0.90,
        )

        filtered, _ = filt.apply(intent(), features(), snapshot)

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("taker flow", filtered.reason)

    def test_blocks_crowded_long_unless_signal_is_strong(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                max_abs_funding_rate=0.001,
                max_crowded_long_ratio=2.0,
            )
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            funding_rate=0.002,
            global_long_short_ratio=2.5,
            taker_buy_sell_ratio=1.2,
        )

        filtered, _ = filt.apply(intent(confidence=0.70), features(), snapshot)

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("crowded long", filtered.reason)

    def test_allows_strong_signal_through_soft_derivatives_warnings(self) -> None:
        filt = DerivativesSignalFilter(DerivativesConfig(enabled=True))
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            taker_buy_sell_ratio=0.90,
        )

        filtered, _ = filt.apply(intent(confidence=0.90), features(), snapshot)

        self.assertEqual(filtered.action, TradeAction.OPEN_LONG)
        self.assertIn("derivatives aligned", filtered.reason)

    def test_hard_blocks_extreme_taker_mismatch_even_for_strong_signal(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                hard_block_extreme_taker_flow=True,
                hard_max_taker_buy_sell_ratio_for_short=1.20,
            )
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            taker_buy_sell_ratio=1.21,
        )

        filtered, _ = filt.apply(
            intent(action=TradeAction.OPEN_SHORT, confidence=0.90),
            features(),
            snapshot,
        )

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("hard-blocked", filtered.reason)

    def test_blocks_weak_long_reversal_without_flow_confirmation(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                block_weak_reversal_entries=True,
                allow_strong_signal_bypass=True,
            )
        )
        weak_rebound = replace(
            features(),
            return_3=0.001,
            return_10=-0.012,
            range_position=0.18,
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            open_interest_change_pct=-0.01,
            taker_buy_sell_ratio=0.88,
        )

        filtered, _ = filt.apply(
            intent(action=TradeAction.OPEN_LONG, confidence=0.90),
            weak_rebound,
            snapshot,
        )

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("weak long reversal", filtered.reason)

    def test_high_vol_scalp_allows_oi_closeout_long_with_soft_taker(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                hard_block_extreme_taker_flow=True,
                block_trend_on_oi_drop=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_confidence=0.78,
                high_vol_scalp_risk_multiplier=0.45,
                high_vol_scalp_take_profit_pct=0.055,
                high_vol_scalp_max_stop_loss_pct=0.026,
                high_vol_scalp_max_hold_seconds=1800,
                high_vol_scalp_first_take_profit_r=1.4,
                high_vol_scalp_first_take_profit_fraction=0.35,
                high_vol_scalp_second_take_profit_r=2.4,
                high_vol_scalp_second_take_profit_fraction=0.25,
                high_vol_scalp_profit_protection_min_favorable_r=0.6,
                high_vol_scalp_profit_protection_drawdown_r=0.35,
                high_vol_scalp_profit_protection_min_current_r=0.15,
            )
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            open_interest_change_pct=-0.012,
            taker_buy_sell_ratio=0.92,
        )

        filtered, _ = filt.apply(
            intent(confidence=0.82),
            replace(
                features(),
                return_3=0.004,
                return_10=0.019,
                trend_strength=0.78,
                whipsaw_score=0.26,
            ),
            snapshot,
        )

        self.assertEqual(filtered.action, TradeAction.OPEN_LONG)
        self.assertEqual(filtered.created_by, "high_vol_scalp")
        self.assertAlmostEqual(filtered.risk_fraction, 0.004 * 0.45)
        self.assertAlmostEqual(filtered.take_profit_pct, 0.055)
        self.assertLessEqual(filtered.max_hold_seconds, 1800)
        self.assertAlmostEqual(filtered.first_take_profit_r, 1.4)
        self.assertAlmostEqual(filtered.first_take_profit_fraction, 0.35)
        self.assertAlmostEqual(filtered.second_take_profit_r, 2.4)
        self.assertAlmostEqual(filtered.second_take_profit_fraction, 0.25)
        self.assertAlmostEqual(filtered.profit_protection_min_favorable_r, 0.6)
        self.assertAlmostEqual(filtered.profit_protection_drawdown_r, 0.35)
        self.assertAlmostEqual(filtered.profit_protection_min_current_r, 0.15)
        self.assertIn("short_squeeze_or_closeout_long", filtered.reason)

    def test_high_vol_scalp_candidate_rejects_weak_rebound_long_taker_fade(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_confidence=0.78,
                high_vol_scalp_min_taker_buy_sell_ratio_for_long=1.08,
            )
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            open_interest_change_pct=-0.024,
            taker_buy_sell_ratio=0.91,
        )

        filtered, _ = filt.apply(
            replace(
                intent(confidence=0.82),
                created_by="high_vol_scalp_candidate",
            ),
            replace(
                features(),
                return_3=0.012,
                return_10=0.018,
                trend_strength=0.78,
                whipsaw_score=0.26,
                range_position=0.98,
            ),
            snapshot,
        )

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertNotEqual(filtered.created_by, "high_vol_scalp")
        self.assertIn("open-interest expansion", filtered.reason)

    def test_high_vol_scalp_allows_oi_closeout_short_with_soft_taker(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                hard_block_extreme_taker_flow=True,
                block_trend_on_oi_drop=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_confidence=0.78,
            )
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            open_interest_change_pct=-0.014,
            taker_buy_sell_ratio=1.05,
        )

        filtered, _ = filt.apply(
            intent(action=TradeAction.OPEN_SHORT, confidence=0.82),
            replace(
                features(),
                return_3=-0.003,
                return_10=-0.020,
                range_position=0.22,
                trend_strength=0.76,
                whipsaw_score=0.30,
            ),
            snapshot,
        )

        self.assertEqual(filtered.action, TradeAction.OPEN_SHORT)
        self.assertEqual(filtered.created_by, "high_vol_scalp")
        self.assertIn("long_capitulation_short", filtered.reason)

    def test_high_vol_scalp_cannot_bypass_hard_taker_block_long(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                hard_block_extreme_taker_flow=True,
                hard_min_taker_buy_sell_ratio_for_long=0.90,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_confidence=0.78,
            )
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            open_interest_change_pct=-0.012,
            taker_buy_sell_ratio=0.82,
        )

        filtered, _ = filt.apply(
            intent(confidence=0.82),
            replace(
                features(),
                return_3=0.004,
                return_10=0.019,
                trend_strength=0.78,
                whipsaw_score=0.26,
            ),
            snapshot,
        )

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("hard-blocked", filtered.reason)
        self.assertNotEqual(filtered.created_by, "high_vol_scalp")

    def test_high_vol_scalp_cannot_bypass_hard_taker_block_short(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                hard_block_extreme_taker_flow=True,
                hard_max_taker_buy_sell_ratio_for_short=1.20,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_confidence=0.78,
            )
        )
        snapshot = DerivativesSnapshot(
            symbol="TESTUSDT",
            timestamp=1.0,
            open_interest_change_pct=-0.014,
            taker_buy_sell_ratio=1.35,
        )

        filtered, _ = filt.apply(
            intent(action=TradeAction.OPEN_SHORT, confidence=0.82),
            replace(
                features(),
                return_3=-0.003,
                return_10=-0.020,
                range_position=0.22,
                trend_strength=0.76,
                whipsaw_score=0.30,
            ),
            snapshot,
        )

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("hard-blocked", filtered.reason)
        self.assertNotEqual(filtered.created_by, "high_vol_scalp")

    def test_high_vol_scalp_candidate_requires_derivatives_validation(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_confidence=0.78,
            )
        )
        filtered, _ = filt.apply(
            replace(
                intent(confidence=0.82),
                created_by="high_vol_scalp_candidate",
            ),
            replace(
                features(),
                return_3=0.004,
                return_10=0.019,
                trend_strength=0.78,
                whipsaw_score=0.26,
            ),
            DerivativesSnapshot(
                symbol="TESTUSDT",
                timestamp=1.0,
                open_interest_change_pct=0.001,
                taker_buy_sell_ratio=1.00,
            ),
        )

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("did not validate", filtered.reason)

    def test_high_vol_continuation_candidate_validates_crash_continuation(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                hard_block_extreme_taker_flow=True,
                hard_max_taker_buy_sell_ratio_for_short=1.10,
                high_vol_scalp_enabled=True,
                high_vol_continuation_enabled=True,
                high_vol_continuation_min_confidence=0.42,
                high_vol_continuation_min_aligned_return_10=0.006,
                high_vol_continuation_min_aligned_return_3=-0.006,
                high_vol_continuation_min_trend_strength=0.30,
                high_vol_continuation_max_whipsaw=0.90,
                high_vol_continuation_min_abs_oi_change=0.004,
                high_vol_continuation_max_taker_buy_sell_ratio_for_short=1.08,
            )
        )

        filtered, _ = filt.apply(
            replace(
                intent(action=TradeAction.OPEN_SHORT, confidence=0.45),
                created_by="high_vol_continuation_candidate",
            ),
            replace(
                features(),
                return_3=-0.001,
                return_10=-0.009,
                trend_strength=0.40,
                whipsaw_score=0.50,
                range_position=0.03,
            ),
            DerivativesSnapshot(
                symbol="TESTUSDT",
                timestamp=1.0,
                open_interest_change_pct=0.006,
                taker_buy_sell_ratio=1.05,
            ),
        )

        self.assertEqual(filtered.action, TradeAction.OPEN_SHORT)
        self.assertEqual(filtered.created_by, "high_vol_scalp")
        self.assertIn("crash_continuation", filtered.reason)

    def test_high_vol_continuation_candidate_cannot_bypass_hard_taker_block(self) -> None:
        filt = DerivativesSignalFilter(
            DerivativesConfig(
                enabled=True,
                hard_block_extreme_taker_flow=True,
                hard_max_taker_buy_sell_ratio_for_short=1.10,
                high_vol_scalp_enabled=True,
                high_vol_continuation_enabled=True,
                high_vol_continuation_min_confidence=0.42,
                high_vol_continuation_min_aligned_return_10=0.006,
                high_vol_continuation_min_aligned_return_3=-0.006,
                high_vol_continuation_min_trend_strength=0.30,
                high_vol_continuation_max_whipsaw=0.90,
                high_vol_continuation_min_abs_oi_change=0.004,
                high_vol_continuation_max_taker_buy_sell_ratio_for_short=1.08,
            )
        )

        filtered, _ = filt.apply(
            replace(
                intent(action=TradeAction.OPEN_SHORT, confidence=0.45),
                created_by="high_vol_continuation_candidate",
            ),
            replace(
                features(),
                return_3=-0.001,
                return_10=-0.009,
                trend_strength=0.40,
                whipsaw_score=0.50,
                range_position=0.03,
            ),
            DerivativesSnapshot(
                symbol="TESTUSDT",
                timestamp=1.0,
                open_interest_change_pct=0.006,
                taker_buy_sell_ratio=1.15,
            ),
        )

        self.assertEqual(filtered.action, TradeAction.HOLD)
        self.assertIn("hard-blocked", filtered.reason)


if __name__ == "__main__":
    unittest.main()
