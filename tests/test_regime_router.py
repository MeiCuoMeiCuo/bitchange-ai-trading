import unittest

from bitchange.core.types import FeatureSnapshot
from bitchange.strategy.regime_router import (
    RegimeRouter,
    adx14,
    choppiness_index14,
)


class RegimeRouterTest(unittest.TestCase):
    def test_clean_trend_has_high_adx_and_low_choppiness(self) -> None:
        history = [100.0 + index for index in range(30)]

        self.assertGreater(adx14(history), 25.0)
        self.assertLess(choppiness_index14(history), 50.0)
        self.assertEqual(RegimeRouter().classify(self._features(history)), "trend")

    def test_back_and_forth_path_is_chop(self) -> None:
        history = [100.0 + (2.0 if index % 2 else -2.0) for index in range(30)]

        self.assertGreater(choppiness_index14(history), 61.8)
        self.assertEqual(RegimeRouter().classify(self._features(history)), "chop")

    def test_short_history_is_mixed(self) -> None:
        history = [100.0, 100.4, 100.1]

        self.assertEqual(RegimeRouter().classify(self._features(history)), "mixed")
        signal = RegimeRouter().signal(self._features(history))
        self.assertFalse(signal.ready)
        self.assertEqual(signal.history_bars, 3)

    def _features(self, history: list[float]) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol="TESTUSDT",
            timestamp=0.0,
            base_exchange="BINANCE",
            mid_price=history[-1],
            return_1=0.0,
            ewma_volatility=0.001,
            order_book_imbalance=0.0,
            cross_exchange_spread=0.0,
            max_spread_pct=0.0001,
            market_regime="normal",
            raw={"mid_history": history},
        )


if __name__ == "__main__":
    unittest.main()
