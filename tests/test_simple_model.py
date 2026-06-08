import unittest

from bitchange.core.types import FeatureSnapshot
from bitchange.models.simple import SimplePredictionModel


class SimplePredictionModelTest(unittest.TestCase):
    def test_dampens_short_after_exhausted_selloff_rebound(self) -> None:
        model = SimplePredictionModel()

        prediction = model.predict(
            self._features(
                return_1=0.008,
                return_3=-0.030,
                return_10=-0.147,
                range_position=0.17,
                ewma_volatility=0.028,
                order_book_imbalance=-0.66,
            )
        )

        self.assertLess(prediction.direction_prob["down"], 0.85)
        self.assertLess(prediction.confidence, 0.55)
        self.assertTrue(
            any("exhaustion_short_guard=on" in reason for reason in prediction.reasons)
        )

    def test_dampens_long_after_exhausted_pump_pullback(self) -> None:
        model = SimplePredictionModel()

        prediction = model.predict(
            self._features(
                return_1=-0.008,
                return_3=0.030,
                return_10=0.147,
                range_position=0.86,
                ewma_volatility=0.028,
                order_book_imbalance=0.66,
            )
        )

        self.assertLess(prediction.direction_prob["up"], 0.85)
        self.assertLess(prediction.confidence, 0.55)
        self.assertTrue(
            any("exhaustion_long_guard=on" in reason for reason in prediction.reasons)
        )

    def test_dampens_long_at_local_high_when_latest_bar_reverses(self) -> None:
        model = SimplePredictionModel()

        prediction = model.predict(
            self._features(
                return_1=-0.0042,
                return_3=0.0064,
                return_10=0.0227,
                range_position=0.87,
                ewma_volatility=0.0032,
                order_book_imbalance=0.10,
            )
        )

        self.assertLess(prediction.direction_prob["up"], 0.95)
        self.assertLess(prediction.confidence, 0.70)
        self.assertTrue(
            any(
                "edge_reversal_long_guard=on" in reason
                for reason in prediction.reasons
            )
        )

    def test_dampens_short_at_local_low_when_latest_bar_rebounds(self) -> None:
        model = SimplePredictionModel()

        prediction = model.predict(
            self._features(
                return_1=0.0038,
                return_3=-0.0072,
                return_10=-0.0212,
                range_position=0.15,
                ewma_volatility=0.0032,
                order_book_imbalance=-0.10,
            )
        )

        self.assertLess(prediction.direction_prob["down"], 0.95)
        self.assertLess(prediction.confidence, 0.70)
        self.assertTrue(
            any(
                "edge_reversal_short_guard=on" in reason
                for reason in prediction.reasons
            )
        )

    def _features(
        self,
        return_1: float,
        return_3: float,
        return_10: float,
        range_position: float,
        ewma_volatility: float,
        order_book_imbalance: float,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="LABUSDT",
            timestamp=100.0,
            base_exchange="BINANCE",
            mid_price=100.0,
            return_1=return_1,
            return_3=return_3,
            return_10=return_10,
            trend_strength=0.78,
            trend_quality=0.70,
            whipsaw_score=0.30,
            ewma_volatility=ewma_volatility,
            order_book_imbalance=order_book_imbalance,
            cross_exchange_spread=0.0,
            max_spread_pct=0.0005,
            market_regime="high_vol",
            range_position=range_position,
        )


if __name__ == "__main__":
    unittest.main()
