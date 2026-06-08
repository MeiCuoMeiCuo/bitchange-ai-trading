import unittest
from dataclasses import replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, OrderType, TradeAction, TradeIntent
from bitchange.strategy.guard import TradeGuard


class TradeGuardTest(unittest.TestCase):
    def test_blocks_entries_during_symbol_cooldown_after_stop_loss(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                stop_loss_cooldown_seconds=1800,
                min_signal_confidence=0.64,
            )
        )
        guard.record_close(
            {
                "symbol": "EDENUSDT",
                "side": "LONG",
                "pnl": -6.0,
                "fee": 0.2,
                "reason": "stop_loss",
            },
            timestamp=100.0,
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "EDENUSDT", confidence=0.82),
            self._features("EDENUSDT", timestamp=200.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("cooldown", guarded.reason)

    def test_allows_reversal_only_with_cleaner_confirmation(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                min_signal_confidence=0.64,
                min_trend_strength=0.56,
                min_trend_return=0.002,
                reverse_after_loss_cooldown_seconds=2700,
                reverse_after_loss_confidence_boost=0.08,
                reverse_after_loss_min_trend_strength=0.78,
            )
        )
        guard.record_close(
            {
                "symbol": "PROMPTUSDT",
                "side": "LONG",
                "pnl": -5.0,
                "fee": 0.1,
                "reason": "stop_loss",
            },
            timestamp=100.0,
        )

        weak_reversal = guard.apply(
            self._intent(TradeAction.OPEN_SHORT, "PROMPTUSDT", confidence=0.70),
            self._features(
                "PROMPTUSDT",
                timestamp=300.0,
                return_10=-0.0025,
                trend_strength=0.70,
            ),
            remaining_seconds=3600,
        )
        strong_reversal = guard.apply(
            self._intent(TradeAction.OPEN_SHORT, "PROMPTUSDT", confidence=0.74),
            self._features(
                "PROMPTUSDT",
                timestamp=301.0,
                return_10=-0.0040,
                trend_strength=0.82,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(weak_reversal.action, TradeAction.HOLD)
        self.assertEqual(strong_reversal.action, TradeAction.OPEN_SHORT)

    def test_blocks_entries_near_simulation_end(self) -> None:
        guard = TradeGuard(StrategyConfig(entry_cutoff_before_end_seconds=900))

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "FIDAUSDT", confidence=0.80),
            self._features("FIDAUSDT", timestamp=100.0),
            remaining_seconds=600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("too close to the end", guarded.reason)

    def test_blocks_entries_when_cross_source_spread_is_too_wide(self) -> None:
        guard = TradeGuard(StrategyConfig(max_entry_spread_pct=0.0018))

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "FIDAUSDT", confidence=0.80),
            self._features("FIDAUSDT", timestamp=100.0, max_spread_pct=0.0024),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("spread", guarded.reason)

    def test_blocks_choppy_entries(self) -> None:
        guard = TradeGuard(
            StrategyConfig(min_trend_quality=0.45, max_whipsaw_score=0.62)
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "FIDAUSDT", confidence=0.80),
            self._features(
                "FIDAUSDT",
                timestamp=100.0,
                trend_quality=0.30,
                whipsaw_score=0.72,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("trend quality", guarded.reason)

    def test_opportunity_score_can_override_small_quality_shortfall(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                opportunity_quality_override_min_score=72.0,
                opportunity_quality_override_tolerance=0.06,
                min_trend_quality=0.58,
                max_whipsaw_score=0.46,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_LONG,
                symbol="BILLUSDT",
                confidence=0.82,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.004,
                stop_loss_pct=0.01,
                take_profit_pct=0.06,
                max_hold_seconds=3600,
                reason="test",
                opportunity_score=74.0,
                opportunity_tier="B",
            ),
            self._features(
                "BILLUSDT",
                timestamp=100.0,
                trend_quality=0.54,
                whipsaw_score=0.50,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)

    def test_blocks_targets_that_are_too_thin_for_fees(self) -> None:
        guard = TradeGuard(StrategyConfig(min_take_profit_pct=0.04))

        guarded = guard.apply(
            self._intent(
                TradeAction.OPEN_LONG,
                "FIDAUSDT",
                confidence=0.82,
                take_profit_pct=0.032,
            ),
            self._features("FIDAUSDT", timestamp=100.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("target is too thin", guarded.reason)

    def test_caps_take_profit_for_fast_5x_exit(self) -> None:
        guard = TradeGuard(StrategyConfig(max_take_profit_pct=0.08))

        guarded = guard.apply(
            self._intent(
                TradeAction.OPEN_LONG,
                "FIDAUSDT",
                confidence=0.82,
                take_profit_pct=0.12,
            ),
            self._features("FIDAUSDT", timestamp=100.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)
        self.assertAlmostEqual(guarded.take_profit_pct, 0.08)
        self.assertIn("fast 5x exit", guarded.reason)

    def test_fast_momentum_can_override_low_quality_and_whipsaw(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                opportunity_quality_override_min_score=68.0,
                min_trend_return=0.0028,
                min_trend_strength=0.62,
                min_trend_quality=0.54,
                max_whipsaw_score=0.52,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="BILLUSDT",
                confidence=0.80,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.008,
                stop_loss_pct=0.012,
                take_profit_pct=0.072,
                max_hold_seconds=3600,
                reason="test",
                opportunity_score=72.5,
                opportunity_tier="B",
            ),
            self._features(
                "BILLUSDT",
                timestamp=100.0,
                return_3=-0.025,
                return_10=-0.010,
                trend_strength=0.70,
                trend_quality=0.29,
                whipsaw_score=0.68,
                order_book_imbalance=-0.83,
                range_position=0.0,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_tier_a_continuation_can_override_low_quality_on_pullback(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                opportunity_quality_override_min_score=68.0,
                tier_a_opportunity_score=80.0,
                min_trend_return=0.0028,
                min_trend_strength=0.62,
                min_trend_quality=0.54,
                max_whipsaw_score=0.52,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="FIDAUSDT",
                confidence=0.82,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.010,
                stop_loss_pct=0.012,
                take_profit_pct=0.072,
                max_hold_seconds=3600,
                reason="test",
                opportunity_score=84.6,
                opportunity_tier="A",
            ),
            self._features(
                "FIDAUSDT",
                timestamp=100.0,
                return_3=-0.008,
                return_10=-0.024,
                trend_strength=0.70,
                trend_quality=0.36,
                whipsaw_score=0.64,
                order_book_imbalance=-0.87,
                range_position=0.21,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_high_tier_b_derivatives_score_can_override_low_quality(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                opportunity_quality_override_min_score=68.0,
                tier_b_opportunity_score=70.0,
                min_trend_return=0.0028,
                min_trend_strength=0.62,
                min_trend_quality=0.54,
                max_whipsaw_score=0.52,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="BILLUSDT",
                confidence=0.80,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.009,
                stop_loss_pct=0.012,
                take_profit_pct=0.072,
                max_hold_seconds=3600,
                reason="test",
                opportunity_score=76.0,
                opportunity_tier="B",
            ),
            self._features(
                "BILLUSDT",
                timestamp=100.0,
                return_3=-0.0021,
                return_10=-0.0172,
                trend_strength=0.70,
                trend_quality=0.40,
                whipsaw_score=0.60,
                order_book_imbalance=-0.12,
                range_position=0.29,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_blocks_after_cycle_level_trade_limit(self) -> None:
        guard = TradeGuard(StrategyConfig(max_entries_per_run=1))
        guard.record_open("FIDAUSDT", timestamp=100.0)

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "EDENUSDT", confidence=0.82),
            self._features("EDENUSDT", timestamp=200.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("cycle-level trade limit", guarded.reason)

    def test_cycle_level_trade_limit_resets_each_scan(self) -> None:
        guard = TradeGuard(StrategyConfig(max_entries_per_run=1))
        guard.record_open("FIDAUSDT", timestamp=100.0)
        guard.begin_cycle()

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "EDENUSDT", confidence=0.82),
            self._features("EDENUSDT", timestamp=200.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)

    def test_blocks_unvalidated_high_vol_scalp_candidate(self) -> None:
        guard = TradeGuard(StrategyConfig(high_vol_scalp_enabled=True))

        guarded = guard.apply(
            self._intent(
                TradeAction.OPEN_LONG,
                "EDENUSDT",
                confidence=0.82,
                created_by="high_vol_scalp_candidate",
            ),
            self._features("EDENUSDT", timestamp=200.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("derivatives validation", guarded.reason)

    def test_blocks_repeated_symbol_entries(self) -> None:
        guard = TradeGuard(StrategyConfig(max_entries_per_symbol=1))
        guard.record_open("FIDAUSDT", timestamp=100.0)

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "FIDAUSDT", confidence=0.82),
            self._features("FIDAUSDT", timestamp=200.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("symbol trade limit", guarded.reason)

    def test_blocks_symbol_entry_cooldown(self) -> None:
        guard = TradeGuard(StrategyConfig(entry_cooldown_seconds=1800))
        guard.record_open("FIDAUSDT", timestamp=100.0)

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "FIDAUSDT", confidence=0.82),
            self._features("FIDAUSDT", timestamp=1000.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("Entry cooldown", guarded.reason)

    def test_blocks_trade_when_order_book_pressure_is_against_side(self) -> None:
        guard = TradeGuard(StrategyConfig(max_opposing_order_book_imbalance=0.55))

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "FIDAUSDT", confidence=0.82),
            self._features(
                "FIDAUSDT",
                timestamp=100.0,
                order_book_imbalance=-0.80,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("order book", guarded.reason)

    def test_opportunity_score_can_override_order_book_pressure(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                opportunity_quality_override_min_score=74.0,
                max_opposing_order_book_imbalance=0.55,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="PROVEUSDT",
                confidence=0.80,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.004,
                stop_loss_pct=0.01,
                take_profit_pct=0.06,
                max_hold_seconds=3600,
                reason="test",
                opportunity_score=78.3,
                opportunity_tier="B",
            ),
            self._features(
                "PROVEUSDT",
                timestamp=100.0,
                order_book_imbalance=0.66,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_blocks_late_breakout_chase_at_range_edge(self) -> None:
        guard = TradeGuard(
            StrategyConfig(max_chase_range_position=0.92, max_chase_return_10=0.008)
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "FIDAUSDT", confidence=0.82),
            self._features(
                "FIDAUSDT",
                timestamp=100.0,
                return_10=0.010,
                range_position=0.97,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("range edge", guarded.reason)

    def test_opportunity_score_can_override_late_chase_guard(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                opportunity_quality_override_min_score=74.0,
                max_chase_range_position=0.92,
                max_chase_return_10=0.008,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="GRASSUSDT",
                confidence=0.80,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.004,
                stop_loss_pct=0.01,
                take_profit_pct=0.06,
                max_hold_seconds=3600,
                reason="test",
                opportunity_score=75.1,
                opportunity_tier="C",
            ),
            self._features(
                "GRASSUSDT",
                timestamp=100.0,
                return_10=-0.010,
                range_position=0.0,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_fast_continuation_bypasses_soft_orderbook_and_chase_blocks(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                high_vol_scalp_enabled=True,
                max_opposing_order_book_imbalance=0.48,
                max_chase_range_position=0.94,
                max_chase_return_10=0.006,
                exhaustion_guard_enabled=True,
                exhaustion_return_10=0.008,
                exhaustion_rebound_return_1=0.003,
                exhaustion_range_edge=0.25,
                exhaustion_min_volatility=0.002,
                min_trend_quality=0.52,
                max_whipsaw_score=0.42,
                high_vol_continuation_min_aligned_return_10=0.006,
                high_vol_continuation_min_aligned_return_3=-0.006,
                high_vol_continuation_min_trend_strength=0.30,
                high_vol_continuation_max_whipsaw=0.90,
            )
        )

        guarded = guard.apply(
            replace(
                self._intent(
                    TradeAction.OPEN_SHORT,
                    "BTWUSDT",
                    confidence=0.45,
                    created_by="high_vol_scalp",
                ),
                reason="test; high_vol_scalp=crash_continuation",
            ),
            self._features(
                "BTWUSDT",
                timestamp=100.0,
                return_1=0.004,
                return_3=-0.001,
                return_10=-0.009,
                trend_strength=0.40,
                trend_quality=0.40,
                whipsaw_score=0.50,
                order_book_imbalance=0.90,
                range_position=0.03,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_blocks_exhausted_selloff_rebound_chase_short(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                exhaustion_guard_enabled=True,
                exhaustion_return_10=0.08,
                exhaustion_rebound_return_1=0.003,
                exhaustion_range_edge=0.25,
                exhaustion_min_volatility=0.012,
            )
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_SHORT, "LABUSDT", confidence=0.82),
            self._features(
                "LABUSDT",
                timestamp=100.0,
                return_1=0.008,
                return_3=-0.030,
                return_10=-0.147,
                range_position=0.17,
                ewma_volatility=0.028,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("exhaustion reversal", guarded.reason)

    def test_blocks_exhausted_pump_pullback_chase_long(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                exhaustion_guard_enabled=True,
                exhaustion_return_10=0.08,
                exhaustion_rebound_return_1=0.003,
                exhaustion_range_edge=0.25,
                exhaustion_min_volatility=0.012,
            )
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "PUMPUSDT", confidence=0.82),
            self._features(
                "PUMPUSDT",
                timestamp=100.0,
                return_1=-0.009,
                return_3=0.028,
                return_10=0.132,
                range_position=0.88,
                ewma_volatility=0.023,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("exhaustion reversal", guarded.reason)

    def test_reduces_edge_reversal_chase_long_risk(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                edge_reversal_guard_enabled=True,
                edge_reversal_return_10=0.018,
                edge_reversal_opposite_return_1=0.002,
                edge_reversal_range_edge=0.82,
                edge_reversal_min_volatility=0.0025,
                edge_reversal_bypass_score=92.0,
                edge_reversal_risk_multiplier=0.35,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_LONG,
                symbol="XMRUSDT",
                confidence=0.82,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.006,
                stop_loss_pct=0.012,
                take_profit_pct=0.10,
                max_hold_seconds=7200,
                reason="test",
                opportunity_score=75.8,
                opportunity_tier="B",
            ),
            self._features(
                "XMRUSDT",
                timestamp=100.0,
                return_1=-0.0042,
                return_3=0.0064,
                return_10=0.0227,
                range_position=0.87,
                ewma_volatility=0.0032,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)
        self.assertAlmostEqual(guarded.risk_fraction, 0.006 * 0.35)
        self.assertIn("edge reversal risk multiplier", guarded.reason)

    def test_reduces_edge_reversal_chase_short_risk(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                edge_reversal_guard_enabled=True,
                edge_reversal_return_10=0.018,
                edge_reversal_opposite_return_1=0.002,
                edge_reversal_range_edge=0.82,
                edge_reversal_min_volatility=0.0025,
                edge_reversal_bypass_score=92.0,
                edge_reversal_risk_multiplier=0.35,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="ESPORTSUSDT",
                confidence=0.84,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.006,
                stop_loss_pct=0.012,
                take_profit_pct=0.10,
                max_hold_seconds=7200,
                reason="test",
                opportunity_score=77.6,
                opportunity_tier="B",
            ),
            self._features(
                "ESPORTSUSDT",
                timestamp=100.0,
                return_1=0.0023,
                return_3=-0.0076,
                return_10=-0.0212,
                range_position=0.09,
                ewma_volatility=0.0030,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)
        self.assertAlmostEqual(guarded.risk_fraction, 0.006 * 0.35)
        self.assertIn("edge reversal risk multiplier", guarded.reason)

    def test_allows_edge_reversal_with_exceptional_score(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                edge_reversal_guard_enabled=True,
                edge_reversal_bypass_score=92.0,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_LONG,
                symbol="XMRUSDT",
                confidence=0.92,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.006,
                stop_loss_pct=0.012,
                take_profit_pct=0.10,
                max_hold_seconds=7200,
                reason="test",
                opportunity_score=93.0,
                opportunity_tier="A",
            ),
            self._features(
                "XMRUSDT",
                timestamp=100.0,
                return_1=-0.0042,
                return_3=0.0064,
                return_10=0.0227,
                range_position=0.87,
                ewma_volatility=0.0032,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)
        self.assertAlmostEqual(guarded.risk_fraction, 0.006)

    def test_blocks_underqualified_clean_trend_shorts(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                short_clean_trend_min_score=84.0,
                short_clean_trend_quality=0.66,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="ZECUSDT",
                confidence=0.82,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.006,
                stop_loss_pct=0.012,
                take_profit_pct=0.08,
                max_hold_seconds=7200,
                reason="test",
                opportunity_score=82.5,
                opportunity_tier="B",
            ),
            self._features(
                "ZECUSDT",
                timestamp=100.0,
                trend_quality=0.70,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("clean-trend shorts", guarded.reason)

    def test_allows_high_score_clean_trend_shorts(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                short_clean_trend_min_score=84.0,
                short_clean_trend_quality=0.66,
            )
        )

        guarded = guard.apply(
            TradeIntent(
                action=TradeAction.OPEN_SHORT,
                symbol="ZECUSDT",
                confidence=0.82,
                entry_type=OrderType.LIMIT,
                leverage=5,
                risk_fraction=0.006,
                stop_loss_pct=0.012,
                take_profit_pct=0.08,
                max_hold_seconds=7200,
                reason="test",
                opportunity_score=85.0,
                opportunity_tier="B",
            ),
            self._features(
                "ZECUSDT",
                timestamp=100.0,
                trend_quality=0.70,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_high_vol_scalp_bypasses_clean_trend_short_score_gate(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                high_vol_scalp_enabled=True,
                short_clean_trend_min_score=84.0,
                short_clean_trend_quality=0.66,
            )
        )

        guarded = guard.apply(
            replace(
                self._intent(TradeAction.OPEN_SHORT, "ZECUSDT", confidence=0.82),
                created_by="high_vol_scalp",
                opportunity_score=72.0,
                opportunity_tier="SCALP",
            ),
            self._features(
                "ZECUSDT",
                timestamp=100.0,
                trend_quality=0.70,
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_SHORT)

    def test_blocks_high_vol_regime_without_symbol_volatility(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                high_vol_regime_min_symbol_volatility=0.0045,
                high_vol_regime_bypass_score=92.0,
            )
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "GRASSUSDT", confidence=0.82),
            self._features(
                "GRASSUSDT",
                timestamp=100.0,
                ewma_volatility=0.0038,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("symbol-level volatility", guarded.reason)

    def test_allows_high_vol_regime_with_symbol_volatility_confirmation(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                high_vol_regime_min_symbol_volatility=0.0045,
                high_vol_regime_bypass_score=92.0,
            )
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "GRASSUSDT", confidence=0.82),
            self._features(
                "GRASSUSDT",
                timestamp=100.0,
                ewma_volatility=0.0048,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)

    def test_blocks_entry_when_short_term_volatility_is_too_chaotic(self) -> None:
        guard = TradeGuard(StrategyConfig(max_entry_ewma_volatility=0.0065))

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "GRASSUSDT", confidence=0.82),
            self._features(
                "GRASSUSDT",
                timestamp=100.0,
                ewma_volatility=0.0072,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("short-term volatility is too explosive", guarded.reason)

    def test_allows_entry_below_chaotic_volatility_cap(self) -> None:
        guard = TradeGuard(StrategyConfig(max_entry_ewma_volatility=0.0065))

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "GRASSUSDT", confidence=0.82),
            self._features(
                "GRASSUSDT",
                timestamp=100.0,
                ewma_volatility=0.0058,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)

    def test_high_vol_scalp_uses_wider_volatility_cap(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                high_vol_scalp_enabled=True,
                max_entry_ewma_volatility=0.0065,
                high_vol_scalp_max_entry_ewma_volatility=0.012,
            )
        )

        guarded = guard.apply(
            replace(
                self._intent(TradeAction.OPEN_LONG, "GRASSUSDT", confidence=0.82),
                created_by="high_vol_scalp",
            ),
            self._features(
                "GRASSUSDT",
                timestamp=100.0,
                ewma_volatility=0.010,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)

    def test_high_vol_scalp_still_blocks_extreme_volatility(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                high_vol_scalp_enabled=True,
                max_entry_ewma_volatility=0.0065,
                high_vol_scalp_max_entry_ewma_volatility=0.012,
            )
        )

        guarded = guard.apply(
            replace(
                self._intent(TradeAction.OPEN_LONG, "GRASSUSDT", confidence=0.82),
                created_by="high_vol_scalp",
            ),
            self._features(
                "GRASSUSDT",
                timestamp=100.0,
                ewma_volatility=0.013,
                market_regime="high_vol",
            ),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("short-term volatility is too explosive", guarded.reason)

    def test_reduces_risk_after_symbol_loss(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                loss_risk_scale_per_loss=0.65,
                min_loss_risk_multiplier=0.35,
            )
        )
        guard.record_close(
            {
                "symbol": "EDENUSDT",
                "side": "LONG",
                "pnl": -6.0,
                "fee": 0.2,
                "reason": "max_hold_time",
            },
            timestamp=100.0,
        )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "EDENUSDT", confidence=0.82),
            self._features("EDENUSDT", timestamp=200.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.OPEN_LONG)
        self.assertAlmostEqual(guarded.risk_fraction, 0.006 * 0.65)
        self.assertIn("reduced risk", guarded.reason)

    def test_blocks_symbol_with_poor_rolling_quality(self) -> None:
        guard = TradeGuard(
            StrategyConfig(
                rolling_symbol_quality_enabled=True,
                symbol_quality_min_trades=3,
                symbol_quality_lookback_trades=5,
                symbol_quality_min_net_pnl=-4.0,
                symbol_quality_min_win_rate=0.34,
                symbol_quality_cooldown_seconds=3600,
            )
        )
        for index, pnl in enumerate([-2.0, -1.8, -1.2], start=1):
            guard.record_close(
                {
                    "symbol": "USELESSUSDT",
                    "side": "LONG",
                    "pnl": pnl,
                    "fee": 0.1,
                    "reason": "max_hold_time",
                },
                timestamp=float(index * 100),
            )

        guarded = guard.apply(
            self._intent(TradeAction.OPEN_LONG, "USELESSUSDT", confidence=0.82),
            self._features("USELESSUSDT", timestamp=500.0),
            remaining_seconds=3600,
        )

        self.assertEqual(guarded.action, TradeAction.HOLD)
        self.assertIn("rolling symbol quality", guarded.reason)

    def _intent(
        self,
        action: TradeAction,
        symbol: str,
        confidence: float,
        take_profit_pct: float = 0.04,
        created_by: str = "strategy_coordinator",
    ) -> TradeIntent:
        return TradeIntent(
            action=action,
            symbol=symbol,
            confidence=confidence,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.006,
            stop_loss_pct=0.01,
            take_profit_pct=take_profit_pct,
            max_hold_seconds=3600,
            reason="test",
            created_by=created_by,
        )

    def _features(
        self,
        symbol: str,
        timestamp: float,
        return_1: float = 0.001,
        return_3: float = 0.002,
        return_10: float = 0.003,
        trend_strength: float = 0.80,
        max_spread_pct: float = 0.0005,
        trend_quality: float = 0.80,
        whipsaw_score: float = 0.20,
        order_book_imbalance: float = 0.0,
        range_position: float = 0.5,
        ewma_volatility: float = 0.002,
        market_regime: str = "trend",
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol=symbol,
            timestamp=timestamp,
            base_exchange="BINANCE",
            mid_price=100.0,
            return_1=return_1,
            return_3=return_3,
            return_10=return_10,
            trend_strength=trend_strength,
            trend_quality=trend_quality,
            whipsaw_score=whipsaw_score,
            ewma_volatility=ewma_volatility,
            order_book_imbalance=order_book_imbalance,
            cross_exchange_spread=0.0,
            max_spread_pct=max_spread_pct,
            market_regime=market_regime,
            range_position=range_position,
        )


if __name__ == "__main__":
    unittest.main()
