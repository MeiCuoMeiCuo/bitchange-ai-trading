from __future__ import annotations

import bisect
import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.core.types import DerivativesSnapshot


BINANCE_DERIVATIVES_RETENTION_MS = 29 * 24 * 60 * 60 * 1000


@dataclass(frozen=True)
class DerivativesReplay:
    snapshots_by_symbol: dict[str, list[DerivativesSnapshot]]
    max_staleness_seconds: int = 900
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_times_by_symbol",
            {
                symbol: [int(snapshot.timestamp * 1000) for snapshot in snapshots]
                for symbol, snapshots in self.snapshots_by_symbol.items()
            },
        )

    def snapshot(self, symbol: str, timestamp_ms: int | float) -> DerivativesSnapshot | None:
        upper = symbol.upper()
        target_ms = int(timestamp_ms * 1000) if timestamp_ms < 10_000_000_000 else int(timestamp_ms)
        times = self._times_by_symbol.get(upper, [])
        if not times:
            return None
        index = bisect.bisect_right(times, target_ms) - 1
        if index < 0:
            return None
        if self.max_staleness_seconds > 0:
            stale_ms = target_ms - times[index]
            if stale_ms > self.max_staleness_seconds * 1000:
                return None
        return self.snapshots_by_symbol[upper][index]

    def coverage(self) -> dict:
        return {
            "symbols": len(self.snapshots_by_symbol),
            "points": sum(len(points) for points in self.snapshots_by_symbol.values()),
            "by_symbol": {
                symbol: len(points)
                for symbol, points in sorted(self.snapshots_by_symbol.items())
            },
            "metadata": self.metadata,
        }


class CoinalyzePublicClient:
    BASE_URL = "https://api.coinalyze.net/v1"

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("Coinalyze API key is required")
        self.api_key = api_key

    def history(
        self,
        endpoint: str,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        convert_to_usd: bool = False,
    ) -> list[dict]:
        params: dict[str, str | int] = {
            "symbols": symbol,
            "interval": _coinalyze_interval(interval),
            "from": int(start_ms / 1000),
            "to": int(end_ms / 1000),
        }
        if convert_to_usd:
            params["convert_to_usd"] = "true"
        return self._get_json(f"/{endpoint}", params)

    def _get_json(self, path: str, params: dict, timeout: int = 20):
        query = urllib.parse.urlencode(params)
        request = urllib.request.Request(
            f"{self.BASE_URL}{path}?{query}",
            headers={
                "User-Agent": "bitchange/0.1",
                "api_key": self.api_key,
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Unexpected Coinalyze response for {path}")
        return payload


def fetch_derivatives_replay(
    symbols: list[str],
    period: str,
    start_ms: int,
    end_ms: int,
    cache_dir: str | Path,
    provider: str = "auto",
    limit: int = 30,
    max_staleness_seconds: int = 900,
    coinalyze_api_key_env: str = "COINALYZE_API_KEY",
    binance: BinanceFuturesPublicClient | None = None,
) -> DerivativesReplay:
    selected_provider = provider.lower().strip() or "auto"
    if selected_provider == "auto":
        selected_provider = (
            "coinalyze" if os.environ.get(coinalyze_api_key_env) else "binance"
        )
    if selected_provider == "none":
        return DerivativesReplay({}, max_staleness_seconds=max_staleness_seconds)

    if selected_provider == "coinalyze":
        replay = fetch_coinalyze_derivatives_history(
            symbols=symbols,
            period=period,
            start_ms=start_ms,
            end_ms=end_ms,
            cache_dir=cache_dir,
            api_key_env=coinalyze_api_key_env,
            limit=limit,
            max_staleness_seconds=max_staleness_seconds,
        )
    elif selected_provider == "binance":
        replay = fetch_binance_derivatives_history(
            symbols=symbols,
            period=period,
            start_ms=start_ms,
            end_ms=end_ms,
            cache_dir=cache_dir,
            limit=limit,
            max_staleness_seconds=max_staleness_seconds,
            binance=binance,
        )
    else:
        raise ValueError(f"Unsupported derivatives history provider: {provider}")

    metadata = dict(replay.metadata)
    metadata["requested_provider"] = provider
    metadata["provider"] = selected_provider
    return DerivativesReplay(
        replay.snapshots_by_symbol,
        max_staleness_seconds=max_staleness_seconds,
        metadata=metadata,
    )


def fetch_binance_derivatives_history(
    symbols: list[str],
    period: str,
    start_ms: int,
    end_ms: int,
    cache_dir: str | Path,
    limit: int = 30,
    max_staleness_seconds: int = 900,
    binance: BinanceFuturesPublicClient | None = None,
) -> DerivativesReplay:
    client = binance or BinanceFuturesPublicClient()
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    retained_start_ms = max(start_ms, now_ms - BINANCE_DERIVATIVES_RETENTION_MS)
    if end_ms < retained_start_ms:
        return DerivativesReplay(
            {},
            max_staleness_seconds=max_staleness_seconds,
            metadata={
                "provider": "binance",
                "retention_miss": True,
                "retained_start_ms": retained_start_ms,
            },
        )

    snapshots_by_symbol = {}
    errors = {}
    for symbol in symbols:
        upper = symbol.upper()
        try:
            payload = _cached_binance_derivatives_payload(
                client=client,
                symbol=upper,
                period=period,
                start_ms=retained_start_ms,
                end_ms=end_ms,
                cache_dir=cache_path,
            )
            snapshots = _snapshots_from_binance_payload(
                symbol=upper,
                payload=payload,
                period=period,
                open_interest_lookback=max(2, limit),
            )
            if snapshots:
                snapshots_by_symbol[upper] = snapshots
        except Exception as exc:  # noqa: BLE001 - sparse pairs should not kill the run
            errors[upper] = str(exc)

    return DerivativesReplay(
        snapshots_by_symbol,
        max_staleness_seconds=max_staleness_seconds,
        metadata={
            "provider": "binance",
            "start_ms": retained_start_ms,
            "end_ms": end_ms,
            "errors": errors,
        },
    )


def fetch_coinalyze_derivatives_history(
    symbols: list[str],
    period: str,
    start_ms: int,
    end_ms: int,
    cache_dir: str | Path,
    api_key_env: str = "COINALYZE_API_KEY",
    limit: int = 30,
    max_staleness_seconds: int = 900,
) -> DerivativesReplay:
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise ValueError(f"Missing Coinalyze API key env var: {api_key_env}")

    client = CoinalyzePublicClient(api_key)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    snapshots_by_symbol = {}
    errors = {}
    for symbol in symbols:
        upper = symbol.upper()
        coinalyze_symbol = _coinalyze_symbol(upper)
        try:
            payload = _cached_coinalyze_derivatives_payload(
                client=client,
                symbol=coinalyze_symbol,
                period=period,
                start_ms=start_ms,
                end_ms=end_ms,
                cache_dir=cache_path,
            )
            snapshots = _snapshots_from_coinalyze_payload(
                symbol=upper,
                payload=payload,
                open_interest_lookback=max(2, limit),
            )
            if snapshots:
                snapshots_by_symbol[upper] = snapshots
        except Exception as exc:  # noqa: BLE001
            errors[upper] = str(exc)

    return DerivativesReplay(
        snapshots_by_symbol,
        max_staleness_seconds=max_staleness_seconds,
        metadata={
            "provider": "coinalyze",
            "start_ms": start_ms,
            "end_ms": end_ms,
            "api_key_env": api_key_env,
            "errors": errors,
        },
    )


def _cached_binance_derivatives_payload(
    client: BinanceFuturesPublicClient,
    symbol: str,
    period: str,
    start_ms: int,
    end_ms: int,
    cache_dir: Path,
) -> dict:
    cache_file = cache_dir / f"binance_derivatives_{symbol}_{period}_{start_ms}_{end_ms}.json"
    wider_cache = _find_covering_binance_derivatives_cache(
        cache_dir,
        symbol,
        period,
        start_ms,
        end_ms,
    )
    if wider_cache is not None and wider_cache != cache_file:
        return json.loads(wider_cache.read_text(encoding="utf-8"))
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    payload = {
        "open_interest": _fetch_binance_series(
            lambda cursor, chunk_end: client.get_open_interest_statistics(
                symbol,
                period=period,
                limit=500,
                start_time_ms=cursor,
                end_time_ms=chunk_end,
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            timestamp_key="timestamp",
            step_ms=_period_ms(period),
            page_limit=500,
        ),
        "global_long_short": _fetch_binance_series(
            lambda cursor, chunk_end: client.get_global_long_short_ratio(
                symbol,
                period=period,
                limit=500,
                start_time_ms=cursor,
                end_time_ms=chunk_end,
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            timestamp_key="timestamp",
            step_ms=_period_ms(period),
            page_limit=500,
        ),
        "top_account": _fetch_binance_series(
            lambda cursor, chunk_end: client.get_top_trader_long_short_account_ratio(
                symbol,
                period=period,
                limit=500,
                start_time_ms=cursor,
                end_time_ms=chunk_end,
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            timestamp_key="timestamp",
            step_ms=_period_ms(period),
            page_limit=500,
        ),
        "top_position": _fetch_binance_series(
            lambda cursor, chunk_end: client.get_top_trader_long_short_position_ratio(
                symbol,
                period=period,
                limit=500,
                start_time_ms=cursor,
                end_time_ms=chunk_end,
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            timestamp_key="timestamp",
            step_ms=_period_ms(period),
            page_limit=500,
        ),
        "taker": _fetch_binance_series(
            lambda cursor, chunk_end: client.get_taker_buy_sell_volume(
                symbol,
                period=period,
                limit=500,
                start_time_ms=cursor,
                end_time_ms=chunk_end,
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            timestamp_key="timestamp",
            step_ms=_period_ms(period),
            page_limit=500,
        ),
        "funding": _fetch_binance_series(
            lambda cursor, chunk_end: client.get_funding_rate_history(
                symbol,
                start_time_ms=cursor,
                end_time_ms=chunk_end,
                limit=1000,
            ),
            start_ms=start_ms,
            end_ms=end_ms,
            timestamp_key="fundingTime",
            step_ms=8 * 60 * 60 * 1000,
            page_limit=1000,
        ),
    }
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _find_covering_binance_derivatives_cache(
    cache_dir: Path,
    symbol: str,
    period: str,
    start_ms: int,
    end_ms: int,
) -> Path | None:
    prefix = f"binance_derivatives_{symbol}_{period}_"
    best: tuple[int, Path] | None = None
    for path in cache_dir.glob(f"{prefix}*.json"):
        suffix = path.name[len(prefix) : -len(".json")]
        try:
            cached_start_raw, cached_end_raw = suffix.rsplit("_", 1)
            cached_start = int(cached_start_raw)
            cached_end = int(cached_end_raw)
        except ValueError:
            continue
        if cached_start <= start_ms and cached_end >= end_ms:
            coverage = cached_end - cached_start
            if best is None or coverage > best[0]:
                best = (coverage, path)
    return None if best is None else best[1]


def _cached_coinalyze_derivatives_payload(
    client: CoinalyzePublicClient,
    symbol: str,
    period: str,
    start_ms: int,
    end_ms: int,
    cache_dir: Path,
) -> dict:
    cache_file = cache_dir / f"coinalyze_derivatives_{symbol}_{period}_{start_ms}_{end_ms}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    payload = {
        "open_interest": client.history(
            "open-interest-history",
            symbol,
            period,
            start_ms,
            end_ms,
            convert_to_usd=True,
        ),
        "funding": client.history(
            "funding-rate-history",
            symbol,
            period,
            start_ms,
            end_ms,
        ),
        "liquidation": client.history(
            "liquidation-history",
            symbol,
            period,
            start_ms,
            end_ms,
            convert_to_usd=True,
        ),
        "long_short": client.history(
            "long-short-ratio-history",
            symbol,
            period,
            start_ms,
            end_ms,
        ),
    }
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _fetch_binance_series(
    fetch_chunk,
    start_ms: int,
    end_ms: int,
    timestamp_key: str,
    step_ms: int,
    page_limit: int,
) -> list[dict]:
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        chunk_end = min(end_ms, cursor + max(1, page_limit - 1) * step_ms)
        chunk = fetch_chunk(cursor, chunk_end)
        if not chunk:
            break
        rows.extend(chunk)
        timestamps = [
            _to_int(row.get(timestamp_key))
            for row in chunk
            if _to_int(row.get(timestamp_key)) is not None
        ]
        if not timestamps:
            break
        next_cursor = max(timestamps) + step_ms
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(chunk) < page_limit:
            break
    return _dedupe_rows(rows, timestamp_key)


def _snapshots_from_binance_payload(
    symbol: str,
    payload: dict,
    period: str,
    open_interest_lookback: int,
) -> list[DerivativesSnapshot]:
    points: dict[int, dict] = {}
    oi_rows = sorted(
        payload.get("open_interest", []),
        key=lambda row: int(row.get("timestamp", 0) or 0),
    )
    oi_values = [
        _to_float(row.get("sumOpenInterestValue"))
        or _to_float(row.get("sumOpenInterest"))
        for row in oi_rows
    ]
    for index, row in enumerate(oi_rows):
        ts = _to_int(row.get("timestamp"))
        if ts is None:
            continue
        current_oi = oi_values[index]
        previous_index = max(0, index - open_interest_lookback + 1)
        previous_oi = oi_values[previous_index] if oi_values else None
        points.setdefault(ts, {})["open_interest"] = current_oi
        points[ts]["open_interest_change_pct"] = _change_pct(current_oi, previous_oi)

    _merge_ratio_rows(points, payload.get("global_long_short", []), "global_long_short_ratio")
    _merge_ratio_rows(points, payload.get("top_account", []), "top_trader_account_ratio")
    _merge_ratio_rows(points, payload.get("top_position", []), "top_trader_position_ratio")
    for row in payload.get("taker", []):
        ts = _to_int(row.get("timestamp"))
        if ts is None:
            continue
        item = points.setdefault(ts, {})
        item["taker_buy_sell_ratio"] = _to_float(row.get("buySellRatio"))
        item["taker_buy_volume"] = _to_float(row.get("buyVol"))
        item["taker_sell_volume"] = _to_float(row.get("sellVol"))

    funding_points = [
        (_to_int(row.get("fundingTime")), _to_float(row.get("fundingRate")))
        for row in payload.get("funding", [])
    ]
    funding_points = [
        (ts, value) for ts, value in funding_points if ts is not None and value is not None
    ]
    funding_points.sort()
    if not points and funding_points:
        for ts, value in funding_points:
            points.setdefault(ts, {})["funding_rate"] = value
    else:
        _merge_latest_funding(points, funding_points)

    snapshots = []
    for ts in sorted(points):
        item = points[ts]
        snapshots.append(
            DerivativesSnapshot(
                symbol=symbol,
                timestamp=ts / 1000,
                open_interest=item.get("open_interest"),
                open_interest_change_pct=item.get("open_interest_change_pct"),
                funding_rate=item.get("funding_rate"),
                global_long_short_ratio=item.get("global_long_short_ratio"),
                top_trader_account_ratio=item.get("top_trader_account_ratio"),
                top_trader_position_ratio=item.get("top_trader_position_ratio"),
                taker_buy_sell_ratio=item.get("taker_buy_sell_ratio"),
                taker_buy_volume=item.get("taker_buy_volume"),
                taker_sell_volume=item.get("taker_sell_volume"),
                liquidation_stream=BinanceFuturesPublicClient().liquidation_stream_url(symbol),
            )
        )
    return snapshots


def _snapshots_from_coinalyze_payload(
    symbol: str,
    payload: dict,
    open_interest_lookback: int,
) -> list[DerivativesSnapshot]:
    points: dict[int, dict] = {}
    oi_history = _history(payload.get("open_interest", []))
    oi_values = [_to_float(row.get("c")) for row in oi_history]
    for index, row in enumerate(oi_history):
        ts = _history_timestamp_ms(row)
        if ts is None:
            continue
        current_oi = oi_values[index]
        previous_index = max(0, index - open_interest_lookback + 1)
        previous_oi = oi_values[previous_index] if oi_values else None
        points.setdefault(ts, {})["open_interest"] = current_oi
        points[ts]["open_interest_change_pct"] = _change_pct(current_oi, previous_oi)

    for row in _history(payload.get("funding", [])):
        ts = _history_timestamp_ms(row)
        if ts is not None:
            points.setdefault(ts, {})["funding_rate"] = _to_float(row.get("c"))

    for row in _history(payload.get("long_short", [])):
        ts = _history_timestamp_ms(row)
        if ts is not None:
            points.setdefault(ts, {})["global_long_short_ratio"] = _to_float(row.get("r"))

    for row in _history(payload.get("liquidation", [])):
        ts = _history_timestamp_ms(row)
        if ts is None:
            continue
        long_liq = _to_float(row.get("l"))
        short_liq = _to_float(row.get("s"))
        item = points.setdefault(ts, {})
        item["long_liquidation"] = long_liq
        item["short_liquidation"] = short_liq
        item["liquidation_imbalance"] = _liquidation_imbalance(long_liq, short_liq)

    return [
        DerivativesSnapshot(
            symbol=symbol,
            timestamp=ts / 1000,
            open_interest=item.get("open_interest"),
            open_interest_change_pct=item.get("open_interest_change_pct"),
            funding_rate=item.get("funding_rate"),
            global_long_short_ratio=item.get("global_long_short_ratio"),
            long_liquidation=item.get("long_liquidation"),
            short_liquidation=item.get("short_liquidation"),
            liquidation_imbalance=item.get("liquidation_imbalance"),
        )
        for ts, item in sorted(points.items())
    ]


def _merge_ratio_rows(points: dict[int, dict], rows: list[dict], field_name: str) -> None:
    for row in rows:
        ts = _to_int(row.get("timestamp"))
        if ts is not None:
            points.setdefault(ts, {})[field_name] = _to_float(row.get("longShortRatio"))


def _merge_latest_funding(
    points: dict[int, dict],
    funding_points: list[tuple[int, float]],
) -> None:
    funding_times = [item[0] for item in funding_points]
    for ts, item in points.items():
        index = bisect.bisect_right(funding_times, ts) - 1
        if index >= 0:
            item["funding_rate"] = funding_points[index][1]


def _history(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    first = rows[0]
    history = first.get("history", []) if isinstance(first, dict) else []
    if not isinstance(history, list):
        return []
    return sorted(history, key=lambda row: int(row.get("t", 0) or 0))


def _history_timestamp_ms(row: dict) -> int | None:
    ts = _to_int(row.get("t"))
    if ts is None:
        return None
    return ts * 1000 if ts < 10_000_000_000 else ts


def _dedupe_rows(rows: list[dict], timestamp_key: str) -> list[dict]:
    by_time = {}
    for row in rows:
        ts = _to_int(row.get(timestamp_key))
        if ts is not None:
            by_time[ts] = row
    return [by_time[ts] for ts in sorted(by_time)]


def _change_pct(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or previous <= 0:
        return None
    return (current - previous) / previous


def _liquidation_imbalance(
    long_liquidation: float | None,
    short_liquidation: float | None,
) -> float | None:
    long_value = max(0.0, long_liquidation or 0.0)
    short_value = max(0.0, short_liquidation or 0.0)
    total = long_value + short_value
    if total <= 0:
        return None
    return (short_value - long_value) / total


def _coinalyze_symbol(symbol: str) -> str:
    if "_PERP." in symbol:
        return symbol
    return f"{symbol}_PERP.A"


def _coinalyze_interval(interval: str) -> str:
    unit = interval[-1]
    value = interval[:-1]
    if unit == "m":
        return f"{value}min"
    if unit == "h":
        return f"{value}hour"
    if unit == "d":
        return "daily" if value == "1" else f"{value}day"
    return interval


def _period_ms(period: str) -> int:
    unit = period[-1]
    value = int(period[:-1])
    if unit == "m":
        return value * 60 * 1000
    if unit == "h":
        return value * 60 * 60 * 1000
    if unit == "d":
        return value * 24 * 60 * 60 * 1000
    raise ValueError(f"Unsupported derivatives period: {period}")


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
