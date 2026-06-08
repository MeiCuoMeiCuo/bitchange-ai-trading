from __future__ import annotations

import time
from dataclasses import asdict

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.core.types import DerivativesSnapshot


class BinanceDerivativesMetricsCollector:
    def __init__(
        self,
        binance: BinanceFuturesPublicClient | None = None,
    ) -> None:
        self.binance = binance or BinanceFuturesPublicClient()

    def snapshot(
        self,
        symbol: str,
        period: str = "5m",
        limit: int = 30,
    ) -> DerivativesSnapshot:
        upper = symbol.upper()
        errors: list[str] = []
        now = time.time()

        open_interest = None
        try:
            row = self.binance.get_open_interest(upper)
            open_interest = _to_float(row.get("openInterest"))
        except Exception as exc:  # noqa: BLE001 - public metrics are sparse for new pairs
            errors.append(f"open_interest:{exc}")

        open_interest_change_pct = None
        try:
            rows = self.binance.get_open_interest_statistics(
                upper,
                period=period,
                limit=max(2, min(limit, 500)),
            )
            open_interest_change_pct = _series_change_pct(
                [_to_float(row.get("sumOpenInterest")) for row in rows]
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"open_interest_hist:{exc}")

        funding_rate = None
        try:
            premium = self.binance.get_premium_index(upper)
            funding_rate = _to_float(premium.get("lastFundingRate"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"funding:{exc}")

        global_long_short_ratio = None
        try:
            rows = self.binance.get_global_long_short_ratio(
                upper,
                period=period,
                limit=1,
            )
            if rows:
                global_long_short_ratio = _to_float(rows[-1].get("longShortRatio"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"global_long_short:{exc}")

        top_trader_account_ratio = None
        try:
            rows = self.binance.get_top_trader_long_short_account_ratio(
                upper,
                period=period,
                limit=1,
            )
            if rows:
                top_trader_account_ratio = _to_float(rows[-1].get("longShortRatio"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"top_account:{exc}")

        top_trader_position_ratio = None
        try:
            rows = self.binance.get_top_trader_long_short_position_ratio(
                upper,
                period=period,
                limit=1,
            )
            if rows:
                top_trader_position_ratio = _to_float(rows[-1].get("longShortRatio"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"top_position:{exc}")

        taker_buy_sell_ratio = None
        taker_buy_volume = None
        taker_sell_volume = None
        try:
            rows = self.binance.get_taker_buy_sell_volume(
                upper,
                period=period,
                limit=1,
            )
            if rows:
                latest = rows[-1]
                taker_buy_sell_ratio = _to_float(latest.get("buySellRatio"))
                taker_buy_volume = _to_float(latest.get("buyVol"))
                taker_sell_volume = _to_float(latest.get("sellVol"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"taker_buy_sell:{exc}")

        return DerivativesSnapshot(
            symbol=upper,
            timestamp=now,
            open_interest=open_interest,
            open_interest_change_pct=open_interest_change_pct,
            funding_rate=funding_rate,
            global_long_short_ratio=global_long_short_ratio,
            top_trader_account_ratio=top_trader_account_ratio,
            top_trader_position_ratio=top_trader_position_ratio,
            taker_buy_sell_ratio=taker_buy_sell_ratio,
            taker_buy_volume=taker_buy_volume,
            taker_sell_volume=taker_sell_volume,
            liquidation_stream=self.binance.liquidation_stream_url(upper),
            errors=errors,
        )

    def snapshots(
        self,
        symbols: list[str],
        period: str = "5m",
        limit: int = 30,
    ) -> list[DerivativesSnapshot]:
        return [self.snapshot(symbol, period=period, limit=limit) for symbol in symbols]


def derivatives_snapshot_to_log(snapshot: DerivativesSnapshot) -> dict:
    return asdict(snapshot)


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _series_change_pct(values: list[float | None]) -> float | None:
    cleaned = [value for value in values if value is not None and value > 0]
    if len(cleaned) < 2:
        return None
    first = cleaned[0]
    last = cleaned[-1]
    if first <= 0:
        return None
    return (last - first) / first
