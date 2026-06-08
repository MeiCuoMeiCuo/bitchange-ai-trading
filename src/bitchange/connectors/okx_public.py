from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

from bitchange.core.types import MarketSnapshot


class OKXPublicClient:
    BASE_URL = "https://www.okx.com"

    def get_snapshot(self, inst_id: str) -> MarketSnapshot:
        query = urllib.parse.urlencode({"instId": inst_id})
        url = f"{self.BASE_URL}/api/v5/market/ticker?{query}"
        request = urllib.request.Request(url, headers={"User-Agent": "bitchange/0.1"})
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))

        row = payload["data"][0]
        bid = float(row["bidPx"])
        ask = float(row["askPx"])
        symbol = inst_id.replace("-", "").replace("SWAP", "")
        return MarketSnapshot(
            exchange="OKX",
            symbol=symbol,
            timestamp=time.time(),
            bid=bid,
            ask=ask,
            last=float(row.get("last", (bid + ask) / 2)),
            bid_size=float(row.get("bidSz", 0.0)),
            ask_size=float(row.get("askSz", 0.0)),
            volume_24h=float(row.get("volCcy24h", 0.0)),
        )
