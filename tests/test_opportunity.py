import unittest
from dataclasses import replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    ModelPrediction,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.strategy.opportunity import OpportunityScorer


class OpportunityScorerTest(unittest.TestCase):
    def test_scores_aligned_breakout_as_tier_a(self) -> None:
        scorer = OpportunityScorer(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                min_opportunity_score=64.0,
                tier_a_opportunity_score=78.0,
                tier_b_opportunity_score=70.0,
                tier_c_opportunity_score=64.0,
            )
        )

        scored = scorer.apply(
            self._intent(),
            self._features(),
            self._prediction(),
            DerivativesSnapshot(
                symbol="BILLUSDT",
                timestamp=1.0,
                open_interest_change_pct=0.018,
                taker_buy_sell_ratio=1.12,
                funding_rate=0.00005,
                global_long_short_ratio=1.05,
                top_trader_position_ratio=1.10,
            ),
        )

        self.assertEqual(scored.action, TradeAction.OPEN_LONG)
        self.assertEqual(scored.opportunity_tier, "A")
        self.assertGreaterEqual(scored.opportunity_score, 78.0)
        self.assertEqual(scored.max_correlated_accounts, 3)

    def test_blocks_low_quality_candidate(self) -> None:
        scorer = OpportunityScorer(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                min_opportunity_score=64.0,
                tier_a_opportunity_score=78.0,
                tier_b_opportunity_score=70.0,
                tier_c_opportunity_score=64.0,
            )
        )

        scored = scorer.apply(
            self._intent(),
            self._features(
                return_3=-0.001,
                return_10=-0.002,
                trend_strength=0.35,
                trend_quality=0.30,
                whipsaw_score=0.80,
                order_book_imbalance=-0.50,
                range_position=0.98,
            ),
            self._prediction(confidence=0.66, expected_return=0.002),
            DerivativesSnapshot(
                symbol="BILLUSDT",
                timestamp=1.0,
                open_interest_change_pct=-0.015,
                taker_buy_sell_ratio=0.88,
            ),
        )

        self.assertEqual(scored.action, TradeAction.HOLD)
        self.assertEqual(scored.opportunity_tier, "REJECT")

    def test_applies_temporary_opportunity_score_bonus(self) -> None:
        scorer = OpportunityScorer(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                min_opportunity_score=64.0,
                tier_a_opportunity_score=78.0,
                tier_b_opportunity_score=70.0,
                tier_c_opportunity_score=64.0,
            )
        )

        scored = scorer.apply(
            replace(self._intent(), opportunity_score_bonus=100.0),
            self._features(),
            self._prediction(),
            None,
        )

        self.assertEqual(scored.action, TradeAction.HOLD)
        self.assertIn("min=164.0", scored.reason)

    def test_high_vol_scalp_uses_lower_score_floor(self) -> None:
        scorer = OpportunityScorer(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_opportunity_score=70.0,
                min_opportunity_score=82.0,
                tier_a_opportunity_score=88.0,
                tier_b_opportunity_score=81.0,
                tier_c_opportunity_score=75.0,
            )
        )

        scored = scorer.apply(
            replace(
                self._intent(),
                created_by="high_vol_scalp",
            ),
            self._features(
                return_3=0.007,
                return_10=0.019,
                trend_strength=0.80,
                trend_quality=0.58,
                whipsaw_score=0.28,
                order_book_imbalance=0.30,
                range_position=0.80,
            ),
            self._prediction(confidence=0.78, expected_return=0.004),
            DerivativesSnapshot(
                symbol="BILLUSDT",
                timestamp=1.0,
                open_interest_change_pct=-0.012,
                taker_buy_sell_ratio=0.84,
            ),
        )

        self.assertEqual(scored.action, TradeAction.OPEN_LONG)
        self.assertIn(scored.opportunity_tier, {"C", "SCALP"})
        self.assertGreaterEqual(scored.opportunity_score, 70.0)

    def test_high_vol_scalp_scores_oi_closeout_as_signal_not_penalty(self) -> None:
        scorer = OpportunityScorer(
            StrategyConfig(
                opportunity_scoring_enabled=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_min_opportunity_score=64.0,
                min_opportunity_score=64.0,
                tier_a_opportunity_score=88.0,
                tier_b_opportunity_score=78.0,
                tier_c_opportunity_score=64.0,
            )
        )
        derivatives = DerivativesSnapshot(
            symbol="BILLUSDT",
            timestamp=1.0,
            open_interest_change_pct=-0.012,
            taker_buy_sell_ratio=0.94,
        )
        normal = scorer.apply(
            self._intent(),
            self._features(
                return_3=0.005,
                return_10=0.018,
                trend_strength=0.78,
                trend_quality=0.58,
                whipsaw_score=0.30,
            ),
            self._prediction(confidence=0.78, expected_return=0.004),
            derivatives,
        )
        scalp = scorer.apply(
            replace(self._intent(), created_by="high_vol_scalp"),
            self._features(
                return_3=0.005,
                return_10=0.018,
                trend_strength=0.78,
                trend_quality=0.58,
                whipsaw_score=0.30,
            ),
            self._prediction(confidence=0.78, expected_return=0.004),
            derivatives,
        )

        self.assertGreater(scalp.opportunity_score, normal.opportunity_score)
        self.assertIn("stage:", scalp.reason)

    def _intent(self) -> TradeIntent:
        return TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="BILLUSDT",
            confidence=0.84,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.004,
            stop_loss_pct=0.01,
            take_profit_pct=0.06,
            max_hold_seconds=3600,
            reason="test",
        )

    def _features(
        self,
        return_3: float = 0.007,
        return_10: float = 0.018,
        trend_strength: float = 0.86,
        trend_quality: float = 0.66,
        whipsaw_score: float = 0.28,
        order_book_imbalance: float = 0.45,
        range_position: float = 0.78,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="BILLUSDT",
            timestamp=1.0,
            base_exchange="BINANCE",
            mid_price=0.07,
            return_1=0.002,
            return_3=return_3,
            return_10=return_10,
            trend_strength=trend_strength,
            trend_quality=trend_quality,
            whipsaw_score=whipsaw_score,
            range_position=range_position,
            ewma_volatility=0.004,
            order_book_imbalance=order_book_imbalance,
            cross_exchange_spread=0.0002,
            max_spread_pct=0.0005,
            market_regime="trend",
        )

    def _prediction(
        self,
        confidence: float = 0.84,
        expected_return: float = 0.006,
    ) -> ModelPrediction:
        return ModelPrediction(
            symbol="BILLUSDT",
            timestamp=1.0,
            horizon_seconds=300,
            direction_prob={"up": 0.82, "down": 0.08, "flat": 0.10},
            expected_return=expected_return,
            predicted_volatility=0.004,
            market_regime="trend",
            slippage_risk="low",
            confidence=confidence,
            reasons=["test"],
            trend_return=0.018,
            trend_strength=0.86,
        )


if __name__ == "__main__":
    unittest.main()
