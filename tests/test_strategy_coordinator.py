import unittest

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, ModelPrediction, TradeAction
from bitchange.strategy.coordinator import StrategyCoordinator


class StrategyCoordinatorTest(unittest.TestCase):
    def test_uses_configured_wider_stop_and_take_profit(self) -> None:
        config = StrategyConfig(
            min_edge=0.0005,
            min_signal_confidence=0.60,
            target_reward_risk=2.0,
            volatility_stop_multiplier=3.2,
            min_stop_loss_pct=0.006,
            max_stop_loss_pct=0.04,
            default_max_hold_seconds=900,
        )
        prediction = ModelPrediction(
            symbol="TESTUSDT",
            timestamp=0.0,
            horizon_seconds=300,
            direction_prob={"up": 0.8, "down": 0.1, "flat": 0.1},
            expected_return=0.001,
            predicted_volatility=0.001,
            market_regime="normal",
            slippage_risk="low",
            confidence=0.70,
        )

        intent = StrategyCoordinator(
            config=config,
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction)

        self.assertEqual(intent.action, TradeAction.OPEN_LONG)
        self.assertEqual(intent.stop_loss_pct, 0.006)
        self.assertEqual(intent.take_profit_pct, 0.012)
        self.assertEqual(intent.max_hold_seconds, 900)

    def test_requires_hourly_trend_confirmation_when_configured(self) -> None:
        config = StrategyConfig(
            min_edge=0.0005,
            min_signal_confidence=0.60,
            min_trend_strength=0.55,
            min_trend_return=0.002,
        )
        prediction = ModelPrediction(
            symbol="TESTUSDT",
            timestamp=0.0,
            horizon_seconds=300,
            direction_prob={"up": 0.8, "down": 0.1, "flat": 0.1},
            expected_return=0.001,
            predicted_volatility=0.002,
            market_regime="normal",
            slippage_risk="low",
            confidence=0.70,
            trend_return=0.0005,
            trend_strength=0.40,
        )

        intent = StrategyCoordinator(
            config=config,
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction)

        self.assertEqual(intent.action, TradeAction.HOLD)
        self.assertIn("hourly trend confirmation", intent.reason)

    def test_high_vol_scalp_candidate_can_bypass_hourly_trend_confirmation(self) -> None:
        config = StrategyConfig(
            min_edge=0.0005,
            min_signal_confidence=0.60,
            min_trend_strength=0.80,
            min_trend_return=0.020,
            high_vol_scalp_enabled=True,
            high_vol_scalp_min_aligned_return_10=0.014,
            high_vol_scalp_min_aligned_return_3=-0.002,
            high_vol_scalp_min_trend_strength=0.70,
            high_vol_scalp_max_whipsaw=0.68,
        )
        prediction = ModelPrediction(
            symbol="TESTUSDT",
            timestamp=0.0,
            horizon_seconds=300,
            direction_prob={"up": 0.8, "down": 0.1, "flat": 0.1},
            expected_return=0.001,
            predicted_volatility=0.002,
            market_regime="normal",
            slippage_risk="low",
            confidence=0.70,
            trend_return=0.0005,
            trend_strength=0.40,
        )
        features = self._features(
            [100.0, 100.4, 100.8],
            return_3=0.005,
            return_10=0.018,
            trend_strength=0.76,
            whipsaw_score=0.30,
        )

        intent = StrategyCoordinator(
            config=config,
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction, features)

        self.assertEqual(intent.action, TradeAction.OPEN_LONG)
        self.assertEqual(intent.created_by, "high_vol_scalp_candidate")
        self.assertIn("high_vol_scalp_candidate", intent.reason)

    def test_high_vol_continuation_candidate_bypasses_low_confidence_gate(self) -> None:
        config = StrategyConfig(
            min_edge=0.0022,
            min_signal_confidence=0.68,
            min_trend_strength=0.68,
            min_trend_return=0.0038,
            high_vol_continuation_enabled=True,
            high_vol_continuation_min_direction_prob=0.80,
            high_vol_continuation_min_confidence=0.42,
            high_vol_continuation_min_edge=0.0010,
            high_vol_continuation_min_aligned_return_10=0.006,
            high_vol_continuation_min_aligned_return_3=-0.006,
            high_vol_continuation_min_trend_strength=0.30,
            high_vol_continuation_max_whipsaw=0.90,
            high_vol_continuation_min_volatility=0.002,
        )
        prediction = ModelPrediction(
            symbol="BTWUSDT",
            timestamp=0.0,
            horizon_seconds=300,
            direction_prob={"up": 0.02, "down": 0.92, "flat": 0.06},
            expected_return=-0.004,
            predicted_volatility=0.006,
            market_regime="trend",
            slippage_risk="low",
            confidence=0.45,
            trend_return=-0.009,
            trend_strength=0.40,
            reasons=["test"],
        )
        features = self._features(
            [100.0, 99.6, 99.1, 98.9, 98.4, 98.0],
            return_3=-0.001,
            return_10=-0.009,
            trend_strength=0.40,
            whipsaw_score=0.50,
        )

        intent = StrategyCoordinator(
            config=config,
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction, features)

        self.assertEqual(intent.action, TradeAction.OPEN_SHORT)
        self.assertEqual(intent.created_by, "high_vol_continuation_candidate")
        self.assertIn("high_vol_continuation_candidate", intent.reason)

    def test_extends_strong_trend_to_hourly_hold(self) -> None:
        config = StrategyConfig(
            min_edge=0.0005,
            min_signal_confidence=0.60,
            min_trend_strength=0.55,
            min_trend_return=0.002,
            target_reward_risk=2.0,
            strong_trend_min_strength=0.75,
            strong_trend_reward_risk=3.5,
            strong_trend_max_hold_seconds=7200,
            strong_trend_breakeven_after_r=1.0,
            strong_trend_trailing_after_r=2.0,
            strong_trend_trailing_distance_r=1.3,
            min_stop_loss_pct=0.006,
            default_max_hold_seconds=3600,
        )
        prediction = ModelPrediction(
            symbol="TESTUSDT",
            timestamp=0.0,
            horizon_seconds=300,
            direction_prob={"up": 0.82, "down": 0.08, "flat": 0.10},
            expected_return=0.003,
            predicted_volatility=0.002,
            market_regime="trend",
            slippage_risk="low",
            confidence=0.80,
            trend_return=0.006,
            trend_strength=0.82,
        )

        intent = StrategyCoordinator(
            config=config,
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction)

        self.assertEqual(intent.action, TradeAction.OPEN_LONG)
        self.assertEqual(intent.max_hold_seconds, 7200)
        self.assertEqual(intent.take_profit_pct, intent.stop_loss_pct * 3.5)
        self.assertEqual(intent.breakeven_after_r, 1.0)
        self.assertEqual(intent.trailing_after_r, 2.0)
        self.assertEqual(intent.trailing_distance_r, 1.3)

    def test_chop_regime_blocks_entry(self) -> None:
        prediction = self._prediction()
        features = self._features(
            [100.0 + (2.0 if index % 2 else -2.0) for index in range(30)]
        )

        intent = StrategyCoordinator(
            config=StrategyConfig(min_edge=0.0005, min_signal_confidence=0.60),
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction, features)

        self.assertEqual(intent.action, TradeAction.HOLD)
        self.assertEqual(intent.reason, "regime=chop")

    def test_mixed_regime_adds_opportunity_score_bonus(self) -> None:
        prediction = self._prediction()
        features = self._features(
            [
                100.0,
                100.24,
                100.42,
                100.50,
                100.46,
                100.30,
                100.07,
                99.82,
                99.62,
                99.51,
                99.52,
                99.65,
                99.86,
                100.11,
                100.33,
                100.47,
                100.49,
                100.40,
                100.21,
                99.96,
            ]
        )

        intent = StrategyCoordinator(
            config=StrategyConfig(min_edge=0.0005, min_signal_confidence=0.60),
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction, features)

        self.assertEqual(intent.action, TradeAction.OPEN_LONG)
        self.assertEqual(intent.opportunity_score_bonus, 10.0)
        self.assertIn("regime=mixed", intent.reason)

    def test_short_regime_history_does_not_add_mixed_penalty(self) -> None:
        prediction = self._prediction()
        features = self._features([100.0, 100.4, 100.1])

        intent = StrategyCoordinator(
            config=StrategyConfig(min_edge=0.0005, min_signal_confidence=0.60),
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction, features)

        self.assertEqual(intent.action, TradeAction.OPEN_LONG)
        self.assertEqual(intent.opportunity_score_bonus, 0.0)
        self.assertIn("regime=warming", intent.reason)

    def test_trend_regime_is_injected_into_reason(self) -> None:
        prediction = self._prediction()
        features = self._features([100.0 + index for index in range(30)])

        intent = StrategyCoordinator(
            config=StrategyConfig(min_edge=0.0005, min_signal_confidence=0.60),
            default_risk_fraction=0.006,
            max_leverage=5,
        ).create_intent(prediction, features)

        self.assertEqual(intent.action, TradeAction.OPEN_LONG)
        self.assertEqual(intent.opportunity_score_bonus, 0.0)
        self.assertIn("regime=trend", intent.reason)

    def _prediction(self) -> ModelPrediction:
        return ModelPrediction(
            symbol="TESTUSDT",
            timestamp=0.0,
            horizon_seconds=300,
            direction_prob={"up": 0.8, "down": 0.1, "flat": 0.1},
            expected_return=0.001,
            predicted_volatility=0.002,
            market_regime="normal",
            slippage_risk="low",
            confidence=0.70,
            reasons=["test"],
        )

    def _features(
        self,
        history: list[float],
        return_3: float = 0.0,
        return_10: float = 0.0,
        trend_strength: float = 0.0,
        whipsaw_score: float = 0.0,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="TESTUSDT",
            timestamp=0.0,
            base_exchange="BINANCE",
            mid_price=history[-1],
            return_1=0.0,
            return_3=return_3,
            return_10=return_10,
            trend_strength=trend_strength,
            whipsaw_score=whipsaw_score,
            ewma_volatility=0.002,
            order_book_imbalance=0.0,
            cross_exchange_spread=0.0,
            max_spread_pct=0.0001,
            market_regime="normal",
            raw={"mid_history": history},
        )


if __name__ == "__main__":
    unittest.main()
