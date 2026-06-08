from __future__ import annotations

import json
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager

from bitchange.core.types import MarketSnapshot


@contextmanager
def _request_hard_timeout(seconds: int):
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _raise_timeout(_signum, _frame):
        raise TimeoutError(f"HTTP request exceeded {seconds}s hard timeout")

    try:
        previous_handler = signal.getsignal(signal.SIGALRM)
        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    except (AttributeError, ValueError):
        yield
        return

    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)


def _curl_read(url: str, timeout: int, hard_timeout: int) -> str | None:
    command = [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--compressed",
        "--connect-timeout",
        str(max(1, min(timeout, 8))),
        "--max-time",
        str(hard_timeout),
        "--header",
        "User-Agent: bitchange/0.1",
        url,
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=hard_timeout + 2,
        )
    except FileNotFoundError:
        return None
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"curl exceeded {hard_timeout + 2}s for Binance request") from exc

    if completed.returncode != 0:
        message = completed.stderr.strip() or completed.stdout.strip()
        raise ConnectionError(
            f"Binance request failed with curl exit {completed.returncode}: "
            f"{message[:500]}"
        )
    return completed.stdout


class BinanceFuturesPublicClient:
    BASE_URL = "https://fapi.binance.com"
    MARKET_WS_BASE_URL = "wss://fstream.binance.com/market"
    PUBLIC_WS_BASE_URL = "wss://fstream.binance.com/public"

    def _get_json(self, path: str, params: dict | None = None, timeout: int = 10):
        query = urllib.parse.urlencode(params or {})
        suffix = f"?{query}" if query else ""
        url = f"{self.BASE_URL}{path}{suffix}"
        request = urllib.request.Request(url, headers={"User-Agent": "bitchange/0.1"})
        hard_timeout = max(timeout + 5, timeout)
        payload = _curl_read(url, timeout, hard_timeout)
        if payload is not None:
            return json.loads(payload)
        with _request_hard_timeout(hard_timeout):
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))

    def list_24h_tickers(self) -> list[dict]:
        payload = self._get_json("/fapi/v1/ticker/24hr", timeout=15)
        if not isinstance(payload, list):
            raise ValueError("Unexpected Binance 24h ticker response")
        return payload

    def get_premium_index(self, symbol: str) -> dict:
        payload = self._get_json(
            "/fapi/v1/premiumIndex",
            {"symbol": symbol.upper()},
        )
        if not isinstance(payload, dict):
            raise ValueError("Unexpected Binance premium index response")
        return payload

    def get_funding_rate_history(
        self,
        symbol: str,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 100,
    ) -> list[dict]:
        params: dict[str, int | str] = {"symbol": symbol.upper(), "limit": limit}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms
        payload = self._get_json("/fapi/v1/fundingRate", params)
        if not isinstance(payload, list):
            raise ValueError("Unexpected Binance funding rate response")
        return payload

    def get_open_interest(self, symbol: str) -> dict:
        payload = self._get_json(
            "/fapi/v1/openInterest",
            {"symbol": symbol.upper()},
        )
        if not isinstance(payload, dict):
            raise ValueError("Unexpected Binance open interest response")
        return payload

    def get_open_interest_statistics(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = 30,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> list[dict]:
        return self._get_futures_data_series(
            "/futures/data/openInterestHist",
            symbol,
            period,
            limit,
            start_time_ms,
            end_time_ms,
            "open interest statistics",
        )

    def get_global_long_short_ratio(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = 1,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> list[dict]:
        return self._get_futures_data_series(
            "/futures/data/globalLongShortAccountRatio",
            symbol,
            period,
            limit,
            start_time_ms,
            end_time_ms,
            "long/short ratio",
        )

    def get_top_trader_long_short_account_ratio(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = 1,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> list[dict]:
        return self._get_futures_data_series(
            "/futures/data/topLongShortAccountRatio",
            symbol,
            period,
            limit,
            start_time_ms,
            end_time_ms,
            "top trader long/short account ratio",
        )

    def get_top_trader_long_short_position_ratio(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = 1,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> list[dict]:
        return self._get_futures_data_series(
            "/futures/data/topLongShortPositionRatio",
            symbol,
            period,
            limit,
            start_time_ms,
            end_time_ms,
            "top trader long/short position ratio",
        )

    def get_taker_buy_sell_volume(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = 30,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> list[dict]:
        return self._get_futures_data_series(
            "/futures/data/takerlongshortRatio",
            symbol,
            period,
            limit,
            start_time_ms,
            end_time_ms,
            "taker buy/sell volume",
        )

    def get_klines(
        self,
        symbol: str,
        interval: str = "5m",
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 1500,
    ) -> list[list]:
        params: dict[str, int | str] = {
            "symbol": symbol.upper(),
            "interval": interval,
            "limit": limit,
        }
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms

        payload = self._get_json("/fapi/v1/klines", params, timeout=15)
        if not isinstance(payload, list):
            raise ValueError("Unexpected Binance kline response")
        return payload

    def get_order_book(self, symbol: str, limit: int = 100) -> dict:
        payload = self._get_json(
            "/fapi/v1/depth",
            {"symbol": symbol.upper(), "limit": limit},
        )
        if not isinstance(payload, dict):
            raise ValueError("Unexpected Binance order book response")
        return payload

    def liquidation_stream_url(self, symbol: str | None = None) -> str:
        if symbol is None:
            stream_name = "!forceOrder@arr"
        else:
            stream_name = f"{symbol.lower()}@forceOrder"
        return f"{self.MARKET_WS_BASE_URL}/ws/{stream_name}"

    def get_snapshot(self, symbol: str) -> MarketSnapshot:
        payload = self._get_json(
            "/fapi/v1/ticker/bookTicker",
            {"symbol": symbol.upper()},
        )

        bid = float(payload["bidPrice"])
        ask = float(payload["askPrice"])
        return MarketSnapshot(
            exchange="BINANCE",
            symbol=symbol.upper(),
            timestamp=time.time(),
            bid=bid,
            ask=ask,
            last=(bid + ask) / 2,
            bid_size=float(payload.get("bidQty", 0.0)),
            ask_size=float(payload.get("askQty", 0.0)),
        )

    def _get_futures_data_series(
        self,
        path: str,
        symbol: str,
        period: str,
        limit: int,
        start_time_ms: int | None,
        end_time_ms: int | None,
        name: str,
    ) -> list[dict]:
        params: dict[str, int | str] = {
            "symbol": symbol.upper(),
            "period": period,
            "limit": limit,
        }
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms
        payload = self._get_json(path, params)
        if not isinstance(payload, list):
            raise ValueError(f"Unexpected Binance {name} response")
        return payload
