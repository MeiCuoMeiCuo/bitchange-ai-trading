import unittest

from bitchange.core.config import SentimentConfig
from bitchange.core.types import OrderType, TradeAction, TradeIntent
from bitchange.strategy.sentiment import MarketSentimentFilter


class FakeBinance:
    def __init__(self, change_pct: float) -> None:
        self.change_pct = change_pct

    def list_24h_tickers(self):
        return [
            {
                "symbol": "BTCUSDT",
                "priceChangePercent": str(self.change_pct),
                "quoteVolume": "1000000000",
            },
            {
                "symbol": "ETHUSDT",
                "priceChangePercent": str(self.change_pct),
                "quoteVolume": "800000000",
            },
            {
                "symbol": "TESTUSDT",
                "priceChangePercent": str(self.change_pct),
                "quoteVolume": "100000000",
            },
        ]

    def get_premium_index(self, symbol: str):
        return {"symbol": symbol, "lastFundingRate": "0.0001"}

    def get_global_long_short_ratio(self, symbol: str, period: str = "5m", limit: int = 1):
        return [
            {
                "symbol": symbol,
                "longShortRatio": "1.2",
                "longAccount": "0.55",
                "shortAccount": "0.45",
            }
        ]


class SentimentFilterTest(unittest.TestCase):
    def _intent(
        self,
        action: TradeAction = TradeAction.OPEN_LONG,
        confidence: float = 0.70,
    ) -> TradeIntent:
        return TradeIntent(
            action=action,
            symbol="TESTUSDT",
            confidence=confidence,
            entry_type=OrderType.LIMIT,
            leverage=2,
            risk_fraction=0.003,
            stop_loss_pct=0.01,
            take_profit_pct=0.02,
            max_hold_seconds=300,
            reason="test",
        )

    def test_rejects_long_when_market_sentiment_is_negative(self) -> None:
        filt = MarketSentimentFilter(
            SentimentConfig(enabled=True, min_alignment_score=0.15),
            binance=FakeBinance(change_pct=-8.0),
        )

        intent, snapshot = filt.apply(self._intent())

        self.assertEqual(intent.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertLess(snapshot.score, 0)

    def test_allows_long_when_market_sentiment_is_positive(self) -> None:
        filt = MarketSentimentFilter(
            SentimentConfig(enabled=True, min_alignment_score=0.15),
            binance=FakeBinance(change_pct=8.0),
        )

        intent, snapshot = filt.apply(self._intent())

        self.assertEqual(intent.action, TradeAction.OPEN_LONG)
        self.assertIsNotNone(snapshot)
        self.assertGreater(snapshot.score, 0)

    def test_rejects_short_against_strong_positive_symbol_momentum(self) -> None:
        filt = MarketSentimentFilter(
            SentimentConfig(
                enabled=True,
                block_short_symbol_momentum_above=0.20,
            ),
            binance=FakeBinance(change_pct=8.0),
        )

        intent, snapshot = filt.apply(
            self._intent(action=TradeAction.OPEN_SHORT, confidence=0.90)
        )

        self.assertEqual(intent.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertGreater(snapshot.symbol_momentum_score, 0.20)
        self.assertIn("symbol_momentum", intent.reason)

    def test_rejects_long_against_strong_negative_symbol_momentum(self) -> None:
        filt = MarketSentimentFilter(
            SentimentConfig(
                enabled=True,
                block_long_symbol_momentum_below=-0.20,
            ),
            binance=FakeBinance(change_pct=-8.0),
        )

        intent, snapshot = filt.apply(
            self._intent(action=TradeAction.OPEN_LONG, confidence=0.90)
        )

        self.assertEqual(intent.action, TradeAction.HOLD)
        self.assertIsNotNone(snapshot)
        self.assertLess(snapshot.symbol_momentum_score, -0.20)
        self.assertIn("symbol_momentum", intent.reason)


if __name__ == "__main__":
    unittest.main()
