"""A single, economically-motivated signal validated honestly out-of-sample.

This is the antithesis of the 12-filter stacked pipeline. It tests ONE
hypothesis with ONE free parameter and judges it only on data never used to
choose that parameter, with a deflated-Sharpe penalty for the size of the
parameter search.

Hypothesis: time-series momentum. Across asset classes, and strongly in
crypto, the sign of an asset's trailing return predicts the sign of its next
return over horizons of weeks. The economic reason is under-reaction to
information plus herding / reflexive flows (funding, leverage) that make trends
persist before they exhaust. If this edge is real it must survive on data we
never optimised on; if it is a search artefact, the deflated Sharpe will expose
it -- exactly as it exposed the original strategy.

Design choices that keep the test honest:
- Daily bars (resampled from hourly): lower turnover, so trading costs do not
  swamp a weak edge, and far fewer degrees of freedom than an hourly system.
- One parameter: the momentum lookback in days. Chosen on the in-sample half.
- Close-to-close fills only -- no peeking at intrabar highs/lows.
- Realistic round-trip cost charged on every change in position.
- Long/short by the sign of trailing return (the canonical TS-momentum form).
"""

from __future__ import annotations

import time

from bitchange.research import stats
from bitchange.research.backtest import Candle, fetch_binance_candles

DAY_MS = 86_400_000

DEFAULT_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "LTCUSDT",
]

# The entire parameter search: a handful of sensible momentum lookbacks.
# n_trials for the deflated Sharpe is exactly len(LOOKBACK_GRID_DAYS).
LOOKBACK_GRID_DAYS = [10, 20, 30, 45, 60, 90]

# Round-trip-ish cost per side: taker fee + a little slippage. A position flip
# (long -> short) pays this twice, matching exit + re-entry.
COST_PER_SIDE = 0.0005


def _daily_closes(candles: list[Candle]) -> dict[int, float]:
    """Last close of each UTC day, keyed by the day index (ms // DAY_MS)."""

    last_by_day: dict[int, tuple[int, float]] = {}
    for candle in candles:
        day = candle.open_time_ms // DAY_MS
        prior = last_by_day.get(day)
        if prior is None or candle.open_time_ms > prior[0]:
            last_by_day[day] = (candle.open_time_ms, candle.close)
    return {day: close for day, (_, close) in last_by_day.items()}


def _aligned_daily_returns(
    candles_by_symbol: dict[str, list[Candle]],
) -> tuple[list[int], dict[str, dict[int, float]]]:
    """Per-symbol daily simple returns indexed by day, plus the shared calendar."""

    closes_by_symbol = {
        symbol: _daily_closes(candles) for symbol, candles in candles_by_symbol.items()
    }
    all_days = sorted({day for closes in closes_by_symbol.values() for day in closes})

    returns_by_symbol: dict[str, dict[int, float]] = {}
    for symbol, closes in closes_by_symbol.items():
        days = sorted(closes)
        rets: dict[int, float] = {}
        for prev, cur in zip(days, days[1:]):
            if cur - prev == 1 and closes[prev] > 0:
                rets[cur] = closes[cur] / closes[prev] - 1.0
        returns_by_symbol[symbol] = rets
    return all_days, returns_by_symbol


def _signal(closes: dict[int, float], day: int, lookback: int) -> float:
    """+1 / -1 / 0 from the sign of the trailing ``lookback``-day return."""

    past = closes.get(day - lookback)
    now = closes.get(day)
    if past is None or now is None or past <= 0:
        return 0.0
    trailing = now / past - 1.0
    if trailing > 0:
        return 1.0
    if trailing < 0:
        return -1.0
    return 0.0


def portfolio_daily_returns(
    candles_by_symbol: dict[str, list[Candle]],
    lookback: int,
) -> list[float]:
    """Equal-weight long/short TS-momentum portfolio, net of costs, per day.

    Position for day t is decided from information available at the close of
    day t-1 (no look-ahead). Return is realised close-to-close on day t. A
    change in a symbol's position incurs ``COST_PER_SIDE`` times the size of
    the change.
    """

    closes_by_symbol = {
        symbol: _daily_closes(candles) for symbol, candles in candles_by_symbol.items()
    }
    all_days = sorted({day for closes in closes_by_symbol.values() for day in closes})

    prev_positions: dict[str, float] = {symbol: 0.0 for symbol in closes_by_symbol}
    series: list[float] = []
    for day in all_days:
        symbol_nets: list[float] = []
        for symbol, closes in closes_by_symbol.items():
            past = closes.get(day - 1 - lookback)
            ref = closes.get(day - 1)
            cur = closes.get(day)
            prev = closes.get(day - 1)
            if cur is None or prev is None or prev <= 0:
                # No tradable bar today: hold flat, no return, no cost.
                prev_positions[symbol] = prev_positions.get(symbol, 0.0)
                continue
            position = 0.0
            if past is not None and ref is not None and past > 0:
                trailing = ref / past - 1.0
                position = 1.0 if trailing > 0 else (-1.0 if trailing < 0 else 0.0)
            gross = position * (cur / prev - 1.0)
            turnover = abs(position - prev_positions.get(symbol, 0.0))
            net = gross - turnover * COST_PER_SIDE
            symbol_nets.append(net)
            prev_positions[symbol] = position
        if symbol_nets:
            series.append(sum(symbol_nets) / len(symbol_nets))
    return series


def _annualised_sharpe(daily_returns: list[float]) -> float:
    return stats.sharpe_ratio(daily_returns) * (365.0**0.5)


def run_momentum_oos(
    symbols: list[str] | None = None,
    days: int = 365,
    interval: str = "1h",
    cache_dir: str = "runs/cache",
) -> dict:
    symbols = symbols or DEFAULT_SYMBOLS
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - days * DAY_MS
    candles_by_symbol = fetch_binance_candles(
        symbols=symbols,
        interval=interval,
        start_ms=start_ms,
        end_ms=end_ms,
        cache_dir=cache_dir,
    )

    # Build each grid candidate's full daily series, then split chronologically.
    full_by_lookback = {
        lookback: portfolio_daily_returns(candles_by_symbol, lookback)
        for lookback in LOOKBACK_GRID_DAYS
    }
    n = min(len(series) for series in full_by_lookback.values())
    split = n // 2

    is_sharpes = {
        lookback: stats.sharpe_ratio(series[:split])
        for lookback, series in full_by_lookback.items()
    }
    # In-sample chooses the single lookback. OOS never informs this choice.
    best_lookback = max(is_sharpes, key=lambda k: is_sharpes[k])

    oos = full_by_lookback[best_lookback][split:n]
    oos_sharpe_obs = stats.sharpe_ratio(oos)
    trial_sharpe_values = list(is_sharpes.values())
    variance_of_trials = stats.stdev(trial_sharpe_values) ** 2

    deflated = stats.deflated_sharpe_ratio(
        observed_sharpe=oos_sharpe_obs,
        n_observations=len(oos),
        skew=stats.skewness(oos),
        kurt=stats.kurtosis(oos),
        n_trials=len(LOOKBACK_GRID_DAYS),
        variance_of_trials=variance_of_trials,
    )
    p_value = stats.two_sided_p_value(oos)

    wins = sum(1 for r in oos if r > 0)
    win_rate = wins / len(oos) if oos else 0.0
    total_return = 1.0
    for r in oos:
        total_return *= 1.0 + r

    passed = deflated >= 0.95 and p_value <= 0.05 and oos_sharpe_obs > 0.0

    return {
        "symbols": symbols,
        "grid": LOOKBACK_GRID_DAYS,
        "selected_lookback": best_lookback,
        "is_days": split,
        "oos_days": len(oos),
        "is_sharpe_ann": _annualised_sharpe(full_by_lookback[best_lookback][:split]),
        "oos_sharpe_ann": _annualised_sharpe(oos),
        "oos_win_rate": win_rate,
        "oos_total_return_pct": (total_return - 1.0) * 100.0,
        "deflated_sharpe": deflated,
        "p_value": p_value,
        "passed": passed,
        "is_sharpe_by_lookback": is_sharpes,
    }


def main() -> None:
    result = run_momentum_oos()
    print("=== single-signal time-series momentum: honest OOS validation ===")
    print(f"symbols={','.join(result['symbols'])}")
    print(f"lookback grid (days)={result['grid']} -> n_trials={len(result['grid'])}")
    print(
        "in-sample Sharpe by lookback: "
        + ", ".join(
            f"{k}d={v:.3f}" for k, v in result["is_sharpe_by_lookback"].items()
        )
    )
    print(
        f"selected lookback={result['selected_lookback']}d "
        f"(chosen on in-sample only)"
    )
    print(
        f"IS days={result['is_days']} OOS days={result['oos_days']} "
        f"IS Sharpe(ann)={result['is_sharpe_ann']:.2f} "
        f"OOS Sharpe(ann)={result['oos_sharpe_ann']:.2f}"
    )
    print(
        f"OOS daily win_rate={result['oos_win_rate']:.1%} "
        f"OOS total_return={result['oos_total_return_pct']:+.2f}%"
    )
    print(
        f"deflated_sharpe={result['deflated_sharpe']:.3f}(>=0.95) "
        f"p_value={result['p_value']:.3f}(<=0.05)"
    )
    print("VERDICT:", "PASS" if result["passed"] else "FAIL")


if __name__ == "__main__":
    main()
