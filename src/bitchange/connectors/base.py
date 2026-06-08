from __future__ import annotations

from typing import Protocol

from bitchange.core.types import MarketSnapshot


class MarketDataClient(Protocol):
    def get_snapshot(self, symbol: str) -> MarketSnapshot:
        """Return a normalized best-effort market snapshot."""
        raise NotImplementedError

