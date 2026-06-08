from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

from bitchange.core.types import MarketSnapshot


class BybitPublicClient:
    BASE_URL = "https://api.bybit.com"

    def get_snapshot(self, symbol: str, category: str = "linear") -> MarketSnapshot:
        query = urllib.parse.urlencode({"category": category, "symbol": symbol.upper()})
        url = f"{self.BASE_URL}/v5/market/tickers?{query}"
        request = urllib.request.Request(url, headers={"User-Agent": "bitchange/0.1"})
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        row = payload["result"]["list"][0]
        bid = float(row["bid1Price"])
        ask = float(row["ask1Price"])
        return MarketSnapshot(
            exchange="BYBIT",
            symbol=symbol.upper(),
            timestamp=time.time(),
            bid=bid,
            ask=ask,
            last=float(row.get("lastPrice", (bid + ask) / 2)),
            bid_size=float(row.get("bid1Size", 0.0)),
            ask_size=float(row.get("ask1Size", 0.0)),
        )
