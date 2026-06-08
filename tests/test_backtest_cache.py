from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bitchange.research.backtest import _find_covering_binance_candle_cache


class BacktestCandleCacheTest(unittest.TestCase):
    def test_finds_narrowest_covering_binance_candle_cache(self) -> None:
        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            narrow = cache_dir / "binance_BILLUSDT_5m_900_2100.json"
            wider = cache_dir / "binance_BILLUSDT_5m_500_2500.json"
            unrelated = cache_dir / "binance_TRUMPUSDT_5m_900_2100.json"
            too_short = cache_dir / "binance_BILLUSDT_5m_900_1900.json"
            for path in (narrow, wider, unrelated, too_short):
                path.write_text("[]", encoding="utf-8")

            found = _find_covering_binance_candle_cache(
                cache_dir,
                "BILLUSDT",
                "5m",
                1000,
                2000,
            )

        self.assertEqual(found, narrow)


if __name__ == "__main__":
    unittest.main()
