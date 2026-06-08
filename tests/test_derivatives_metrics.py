import unittest

from bitchange.connectors.derivatives import BinanceDerivativesMetricsCollector


class FakeBinanceDerivativesClient:
    def get_open_interest(self, symbol):
        return {"openInterest": "1000.5", "symbol": symbol}

    def get_open_interest_statistics(self, symbol, period="5m", limit=30):
        return [
            {"sumOpenInterest": "900"},
            {"sumOpenInterest": "990"},
        ]

    def get_premium_index(self, symbol):
        return {"lastFundingRate": "0.0001"}

    def get_global_long_short_ratio(self, symbol, period="5m", limit=1):
        return [{"longShortRatio": "1.2"}]

    def get_top_trader_long_short_account_ratio(self, symbol, period="5m", limit=1):
        return [{"longShortRatio": "1.4"}]

    def get_top_trader_long_short_position_ratio(self, symbol, period="5m", limit=1):
        return [{"longShortRatio": "1.6"}]

    def get_taker_buy_sell_volume(self, symbol, period="5m", limit=1):
        return [{"buySellRatio": "1.8", "buyVol": "180", "sellVol": "100"}]

    def liquidation_stream_url(self, symbol=None):
        return f"wss://example.test/{symbol.lower()}@forceOrder"


class DerivativesMetricsCollectorTest(unittest.TestCase):
    def test_builds_derivatives_snapshot_from_public_metrics(self) -> None:
        collector = BinanceDerivativesMetricsCollector(FakeBinanceDerivativesClient())

        snapshot = collector.snapshot("btcusdt")

        self.assertEqual(snapshot.symbol, "BTCUSDT")
        self.assertAlmostEqual(snapshot.open_interest, 1000.5)
        self.assertAlmostEqual(snapshot.open_interest_change_pct, 0.10)
        self.assertAlmostEqual(snapshot.funding_rate, 0.0001)
        self.assertAlmostEqual(snapshot.global_long_short_ratio, 1.2)
        self.assertAlmostEqual(snapshot.top_trader_account_ratio, 1.4)
        self.assertAlmostEqual(snapshot.top_trader_position_ratio, 1.6)
        self.assertAlmostEqual(snapshot.taker_buy_sell_ratio, 1.8)
        self.assertEqual(snapshot.errors, [])


if __name__ == "__main__":
    unittest.main()
