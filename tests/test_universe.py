import unittest

from bitchange.core.config import UniverseConfig
from bitchange.strategy.universe import VolatilityUniverseSelector


class FakeBinance:
    def list_24h_tickers(self):
        return [
            {
                "symbol": "QUIETUSDT",
                "priceChangePercent": "0.5",
                "quoteVolume": "100000000",
            },
            {
                "symbol": "WILDUSDT",
                "priceChangePercent": "-12.0",
                "quoteVolume": "80000000",
            },
            {
                "symbol": "THINUSDT",
                "priceChangePercent": "40.0",
                "quoteVolume": "100000",
            },
            {
                "symbol": "USDCUSDT",
                "priceChangePercent": "1.0",
                "quoteVolume": "90000000",
            },
        ]


class UniverseSelectorTest(unittest.TestCase):
    def test_selects_liquid_high_volatility_symbols(self) -> None:
        selector = VolatilityUniverseSelector(
            UniverseConfig(
                enabled=True,
                top_n=2,
                min_quote_volume=50_000_000.0,
                exclude_symbols=["USDCUSDT"],
            ),
            binance=FakeBinance(),
        )

        candidates = selector.select()

        self.assertEqual([candidate.symbol for candidate in candidates], ["WILDUSDT", "QUIETUSDT"])


if __name__ == "__main__":
    unittest.main()
