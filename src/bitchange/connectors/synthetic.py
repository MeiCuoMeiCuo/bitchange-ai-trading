from __future__ import annotations

import random
import time
from collections.abc import Iterator

from bitchange.core.types import MarketSnapshot


class SyntheticMarketStream:
    """Small deterministic market simulator for MVP paper runs."""

    def __init__(
        self,
        symbols: list[str],
        exchanges: list[str],
        initial_prices: dict[str, float],
        steps: int,
        interval_seconds: int,
        seed: int,
    ) -> None:
        self.symbols = symbols
        self.exchanges = exchanges
        self.prices = {
            symbol: float(initial_prices.get(symbol, 100.0)) for symbol in symbols
        }
        self.steps = steps
        self.interval_seconds = interval_seconds
        self.random = random.Random(seed)
        self.start_ts = time.time()

    def __iter__(self) -> Iterator[list[MarketSnapshot]]:
        for step in range(self.steps):
            timestamp = self.start_ts + step * self.interval_seconds
            snapshots: list[MarketSnapshot] = []

            for symbol in self.symbols:
                drift = 0.00002
                shock = self.random.gauss(0.0, 0.0018)
                jump = self.random.choice([0.0] * 98 + [0.008, -0.008])
                self.prices[symbol] = max(0.01, self.prices[symbol] * (1 + drift + shock + jump))

                for exchange in self.exchanges:
                    exchange_bias = self._exchange_bias(exchange)
                    mid = self.prices[symbol] * (1 + exchange_bias)
                    spread_pct = 0.0002 + abs(self.random.gauss(0, 0.00008))
                    bid = mid * (1 - spread_pct / 2)
                    ask = mid * (1 + spread_pct / 2)
                    bid_size = max(1.0, self.random.lognormvariate(3.0, 0.5))
                    ask_size = max(1.0, self.random.lognormvariate(3.0, 0.5))

                    snapshots.append(
                        MarketSnapshot(
                            exchange=exchange,
                            symbol=symbol,
                            timestamp=timestamp,
                            bid=bid,
                            ask=ask,
                            last=mid,
                            bid_size=bid_size,
                            ask_size=ask_size,
                            volume_24h=self.random.uniform(1_000_000, 50_000_000),
                        )
                    )

            yield snapshots

    def _exchange_bias(self, exchange: str) -> float:
        if exchange.upper() == "BINANCE":
            return 0.0
        if exchange.upper() == "OKX":
            return self.random.gauss(0.00008, 0.00015)
        if exchange.upper() == "BYBIT":
            return self.random.gauss(-0.00004, 0.00018)
        return self.random.gauss(0.0, 0.0002)

