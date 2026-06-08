import pickle
import unittest

from bitchange.core.types import FeatureSnapshot, ModelPrediction
from bitchange.models.gbm import GBMPredictionModel


class DummyGBM:
    classes_ = [0, 1, 2]

    def predict_proba(self, rows):
        return [[0.2, 0.3, 0.5] for _ in rows]


class GBMPredictionModelTest(unittest.TestCase):
    def test_predict_returns_model_prediction_with_gbm_probabilities(self) -> None:
        model_path = self.tmp_path("direction_gbm_20990101.pkl")
        meta_path = self.tmp_path("direction_gbm_20990101.meta.json")
        payload = {
            "model": DummyGBM(),
            "feature_names": [
                "return_1",
                "ewma_volatility",
                "symbol_BTCUSDT",
                "meta_direction",
            ],
            "inverse_label_map": {0: -1, 1: 0, 2: 1},
        }
        with model_path.open("wb") as handle:
            pickle.dump(payload, handle)
        meta_path.write_text(
            '{"feature_names":["return_1","ewma_volatility","symbol_BTCUSDT","meta_direction"],'
            '"horizon_minutes":30}',
            encoding="utf-8",
        )

        model = GBMPredictionModel(model_path)
        prediction = model.predict(
            FeatureSnapshot(
                symbol="BTCUSDT",
                timestamp=1.0,
                base_exchange="BINANCE",
                mid_price=100.0,
                return_1=0.001,
                ewma_volatility=0.002,
                order_book_imbalance=0.0,
                cross_exchange_spread=0.0,
                max_spread_pct=0.0,
                market_regime="normal",
                raw={
                    "open_price": 99.8,
                    "high_price": 100.2,
                    "low_price": 99.7,
                    "close_price": 100.0,
                    "quote_volume": 1_000_000.0,
                },
            )
        )

        self.assertIsInstance(prediction, ModelPrediction)
        self.assertEqual(prediction.horizon_seconds, 1800)
        self.assertAlmostEqual(prediction.direction_prob["down"], 0.2)
        self.assertAlmostEqual(prediction.direction_prob["flat"], 0.3)
        self.assertAlmostEqual(prediction.direction_prob["up"], 0.5)
        self.assertAlmostEqual(prediction.expected_return, 0.003)
        self.assertAlmostEqual(prediction.confidence, 0.5)

    def tmp_path(self, name: str):
        import tempfile
        from pathlib import Path

        if not hasattr(self, "_tmp_dir"):
            self._tmp_dir = tempfile.TemporaryDirectory()
        return Path(self._tmp_dir.name) / name

    def tearDown(self) -> None:
        if hasattr(self, "_tmp_dir"):
            self._tmp_dir.cleanup()


if __name__ == "__main__":
    unittest.main()
