from __future__ import annotations

import math
from dataclasses import dataclass

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.core.config import UniverseConfig


@dataclass(frozen=True)
class UniverseCandidate:
    symbol: str
    change_pct: float
    abs_change_pct: float
    quote_volume: float
    score: float


class VolatilityUniverseSelector:
    STABLE_BASES = {"USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI"}

    def __init__(
        self,
        config: UniverseConfig,
        binance: BinanceFuturesPublicClient | None = None,
    ) -> None:
        self.config = config
        self.binance = binance or BinanceFuturesPublicClient()

    def select(self, limit: int | None = None) -> list[UniverseCandidate]:
        if self.config.source_exchange.upper() != "BINANCE":
            raise ValueError("Only Binance universe scanning is supported for now.")

        rows = self.binance.list_24h_tickers()
        candidates = [candidate for row in rows if (candidate := self._parse(row))]
        candidates.sort(key=lambda candidate: candidate.score, reverse=True)
        return candidates[: (limit or self.config.top_n)]

    def _parse(self, row: dict) -> UniverseCandidate | None:
        symbol = str(row.get("symbol", "")).upper()
        quote = self.config.quote_asset.upper()

        if not symbol.endswith(quote):
            return None
        if symbol in self.config.exclude_symbols:
            return None

        base = symbol[: -len(quote)]
        if base in self.STABLE_BASES:
            return None

        try:
            change_pct = float(row.get("priceChangePercent", 0.0))
            quote_volume = float(row.get("quoteVolume", 0.0))
        except (TypeError, ValueError):
            return None

        if quote_volume < self.config.min_quote_volume:
            return None

        abs_change_pct = abs(change_pct)
        volume_factor = math.log10(max(quote_volume, 10.0))
        score = abs_change_pct * volume_factor
        return UniverseCandidate(
            symbol=symbol,
            change_pct=change_pct,
            abs_change_pct=abs_change_pct,
            quote_volume=quote_volume,
            score=score,
        )
