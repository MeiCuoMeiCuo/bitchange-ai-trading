import unittest

from bitchange.core.types import MarketSnapshot
from bitchange.models.simple import FeatureBuilder


class FeatureBuilderTest(unittest.TestCase):
    def test_trend_quality_scores_cleaner_paths_above_choppy_paths(self) -> None:
        clean = FeatureBuilder(base_exchange="BINANCE")
        choppy = FeatureBuilder(base_exchange="BINANCE")

        clean_features = None
        for index, price in enumerate([100, 101, 102, 103, 104, 105, 106, 107]):
            clean_features = clean.build("TESTUSDT", [self._snapshot(price, index)])

        choppy_features = None
        for index, price in enumerate([100, 102, 99, 103, 98, 104, 97, 105]):
            choppy_features = choppy.build("TESTUSDT", [self._snapshot(price, index)])

        self.assertIsNotNone(clean_features)
        self.assertIsNotNone(choppy_features)
        self.assertGreater(clean_features.trend_quality, choppy_features.trend_quality)
        self.assertLess(clean_features.whipsaw_score, choppy_features.whipsaw_score)

    def test_range_position_marks_price_near_recent_high(self) -> None:
        builder = FeatureBuilder(base_exchange="BINANCE")

        features = None
        for index, price in enumerate([100, 101, 102, 101, 103, 104, 105]):
            features = builder.build("TESTUSDT", [self._snapshot(price, index)])

        self.assertIsNotNone(features)
        self.assertGreater(features.range_position, 0.90)
        self.assertEqual(features.raw["mid_history"][-1], 105)
        self.assertGreaterEqual(len(features.raw["mid_history"]), 7)

    def _snapshot(self, price: float, timestamp: float) -> MarketSnapshot:
        return MarketSnapshot(
            exchange="BINANCE",
            symbol="TESTUSDT",
            timestamp=timestamp,
            bid=price * 0.9999,
            ask=price * 1.0001,
            last=price,
            bid_size=100.0,
            ask_size=90.0,
        )


if __name__ == "__main__":
    unittest.main()
