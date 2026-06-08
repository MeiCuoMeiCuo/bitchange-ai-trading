#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from bitchange.cli import build_strategy_variants
from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.core.config import load_config
from bitchange.research.backtest import (
    _aggregate_validation,
    _max_symbol_profit_contribution,
    _validation_gate,
    _validation_score,
    fetch_binance_candles,
    run_binance_backtest,
)


DEFAULT_EXCLUDES = {
    "USDCUSDT",
    "BUSDUSDT",
    "TUSDUSDT",
    "FDUSDUSDT",
    "USDPUSDT",
    "DAIUSDT",
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run lookahead-safe high-volatility walk-forward validation. "
            "Each fold selects symbols from the previous selection window "
            "and validates the following window."
        )
    )
    parser.add_argument("--config", default="configs/real_paper_guard90_1h_target50.toml")
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--selection-days", type=int, default=30)
    parser.add_argument("--validation-days", type=int, default=28)
    parser.add_argument("--folds", type=int, default=13)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--selection-interval", default="1h")
    parser.add_argument("--accounts", type=int, default=10)
    parser.add_argument("--model", default="simple", choices=["simple", "gbm"])
    parser.add_argument("--model-path", default="")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument(
        "--min-selected-symbols",
        type=int,
        default=0,
        help=(
            "Minimum symbols required to validate a fold. Defaults to --top-n "
            "for strict historical comparability; set lower to model live "
            "behavior where the strategy trades fewer symbols when only a few "
            "pass quality filters."
        ),
    )
    parser.add_argument("--candidate-pool", type=int, default=120)
    parser.add_argument("--min-current-quote-volume", type=float, default=15_000_000.0)
    parser.add_argument("--min-selection-quote-volume", type=float, default=200_000_000.0)
    parser.add_argument(
        "--context-symbols",
        default="",
        help=(
            "Optional comma-separated non-traded symbols used only for market "
            "psychology/regime context, e.g. BTCUSDT,ETHUSDT,SOLUSDT."
        ),
    )
    parser.add_argument("--gate", default="90", choices=["60", "90", "production"])
    parser.add_argument("--cache-dir", default="runs/cache")
    parser.add_argument(
        "--end-date",
        default="",
        help="Optional UTC validation end date in YYYY-MM-DD format for reproducible reruns.",
    )
    parser.add_argument(
        "--candidate-file",
        default="",
        help=(
            "Optional JSON/text file with candidate symbols. JSON summary files "
            "may be reused directly via their top-level candidates field."
        ),
    )
    parser.add_argument(
        "--selection-file",
        default="",
        help=(
            "Optional prior summary JSON whose fold_selections should be replayed "
            "exactly. This skips selection-candle fetching and isolates strategy "
            "changes from symbol-selection changes."
        ),
    )
    parser.add_argument(
        "--symbol-memory",
        action="store_true",
        help="Remember symbols that hurt completed validation folds.",
    )
    parser.add_argument(
        "--symbol-memory-mode",
        choices=["exclude", "penalize"],
        default="exclude",
        help=(
            "How remembered losing symbols affect future folds. 'exclude' fully "
            "quarantines them; 'penalize' keeps them eligible but subtracts a "
            "selection-score penalty."
        ),
    )
    parser.add_argument("--symbol-memory-min-net", type=float, default=-24.0)
    parser.add_argument("--symbol-memory-cooldown-folds", type=int, default=3)
    parser.add_argument("--symbol-memory-penalty", type=float, default=22.0)
    parser.add_argument("--log", default="")
    parser.add_argument("--report", default="")
    args = parser.parse_args()

    config = load_config(args.config)
    context_symbols = [
        symbol.strip().upper()
        for symbol in args.context_symbols.split(",")
        if symbol.strip()
    ]
    day_ms = 24 * 60 * 60 * 1000
    if args.end_date:
        now_ms = _parse_end_date_ms(args.end_date)
    else:
        now_ms = int(time.time() * 1000)
        now_ms -= now_ms % day_ms
    validation_ms = args.validation_days * 24 * 60 * 60 * 1000
    selection_ms = args.selection_days * 24 * 60 * 60 * 1000
    covered_ms = min(args.days * 24 * 60 * 60 * 1000, args.folds * validation_ms)
    first_validation_start_ms = now_ms - covered_ms
    selection_history_start_ms = first_validation_start_ms - selection_ms

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(args.log or f"runs/highvol_1y_walkforward_{stamp}.json")
    report_path = Path(args.report or f"runs/highvol_1y_walkforward_report_{stamp}.md")
    fold_log_dir = log_path.with_suffix("")
    fold_log_dir.mkdir(parents=True, exist_ok=True)

    replayed_selections = (
        _load_fold_selections(args.selection_file) if args.selection_file else {}
    )
    if replayed_selections:
        candidates = list(
            dict.fromkeys(
                symbol
                for selection in replayed_selections.values()
                for symbol in selection["symbols"]
            )
        )
    elif args.candidate_file:
        candidates = _load_candidate_symbols(args.candidate_file)
    else:
        client = BinanceFuturesPublicClient()
        candidates = _candidate_symbols(
            client=client,
            candidate_pool=args.candidate_pool,
            min_current_quote_volume=args.min_current_quote_volume,
        )
    config_excludes = {symbol.upper() for symbol in config.universe.exclude_symbols}
    if config_excludes:
        candidates = [symbol for symbol in candidates if symbol not in config_excludes]
    print(
        "candidate_pool="
        f"{len(candidates)} selection_history={_iso(selection_history_start_ms)}"
        f"..{_iso(now_ms)}"
    )

    selection_candles = {}
    if replayed_selections:
        print(f"replaying fold selections from {args.selection_file}")
    else:
        for index, symbol in enumerate(candidates, start=1):
            if index == 1 or index % 10 == 0 or index == len(candidates):
                print(f"fetching selection candles {index}/{len(candidates)} {symbol}")
            try:
                selection_candles[symbol] = fetch_binance_candles(
                    symbols=[symbol],
                    interval=args.selection_interval,
                    start_ms=selection_history_start_ms,
                    end_ms=now_ms,
                    cache_dir=args.cache_dir,
                )[symbol]
            except Exception as exc:  # pragma: no cover - network edge
                print(f"selection_fetch_error symbol={symbol} error={exc}")

    fold_results = []
    fold_selections = []
    symbol_memory: dict[str, dict] = {}
    min_selected_symbols = args.min_selected_symbols or args.top_n
    for fold_index in range(max(1, covered_ms // validation_ms)):
        fold_number = fold_index + 1
        fold_start_ms = first_validation_start_ms + fold_index * validation_ms
        fold_end_ms = min(fold_start_ms + validation_ms, now_ms)
        selection_start_ms = fold_start_ms - selection_ms
        excluded_symbols, symbol_penalties = _active_symbol_memory(
            symbol_memory,
            current_fold=fold_number,
            mode=args.symbol_memory_mode if args.symbol_memory else "",
        )
        replayed_selection = replayed_selections.get(fold_number)
        if replayed_selection is None:
            ranked = _rank_high_vol_symbols(
                selection_candles,
                start_ms=selection_start_ms,
                end_ms=fold_start_ms,
                top_n=args.top_n,
                min_quote_volume=args.min_selection_quote_volume,
                selection_days=args.selection_days,
                excluded_symbols=excluded_symbols,
                symbol_penalties=symbol_penalties,
            )
            selection_replayed = False
        else:
            ranked = replayed_selection["ranking"]
            selection_replayed = True
        symbols = [row["symbol"] for row in ranked]
        selection_quality = _selection_quality_metrics(ranked)
        quality_reject_reason = _selection_quality_reject_reason(
            selection_quality,
            config,
        )
        variant_route, fold_variants = _build_selection_routed_variants(
            config,
            args.accounts,
            selection_quality,
        )
        fold_selections.append(
            {
                "fold": fold_number,
                "selection_start_ms": selection_start_ms,
                "selection_end_ms": fold_start_ms,
                "validation_start_ms": fold_start_ms,
                "validation_end_ms": fold_end_ms,
                "quarantined_symbols": sorted(excluded_symbols),
                "penalized_symbols": dict(sorted(symbol_penalties.items())),
                "selection_replayed": selection_replayed,
                "selection_quality": selection_quality,
                "selection_quality_reject_reason": quality_reject_reason,
                "variant_route": variant_route,
                "symbols": symbols,
                "ranking": ranked,
            }
        )
        print(
            f"fold={fold_number} "
            f"select={_iso(selection_start_ms)}..{_iso(fold_start_ms)} "
            f"validate={_iso(fold_start_ms)}..{_iso(fold_end_ms)} "
            f"route={variant_route} symbols={','.join(symbols)}"
        )
        if quality_reject_reason:
            print(
                f"fold_skip fold={fold_number} "
                f"reason={quality_reject_reason} "
                f"avg_score={selection_quality['avg_selection_score']:.2f} "
                f"avg_return={selection_quality['avg_return_pct']:.2f} "
                f"top_eff={selection_quality['top_trend_efficiency']:.3f} "
                f"positive_returns={selection_quality['positive_return_count']}"
            )
            fold_results.append(
                {
                    "event": "validation_fold_skipped",
                    "fold": fold_number,
                    "start_ms": fold_start_ms,
                    "end_ms": fold_end_ms,
                    "skip_reason": quality_reject_reason,
                    "selection_quality": selection_quality,
                    "variant_route": variant_route,
                    "selection": ranked,
                    "accounts": [],
                }
            )
            continue
        if len(symbols) < min_selected_symbols:
            fold_results.append(
                {
                    "event": "validation_fold_error",
                    "fold": fold_number,
                    "start_ms": fold_start_ms,
                    "end_ms": fold_end_ms,
                    "error": (
                        f"Only {len(symbols)} symbols passed selection; "
                        f"required {min_selected_symbols}."
                    ),
                    "accounts": [],
                }
            )
            continue

        fold_log = fold_log_dir / f"{log_path.stem}_fold{fold_index + 1:02d}.jsonl"
        try:
            result = run_binance_backtest(
                config=config,
                symbols=symbols,
                variants=fold_variants,
                days=args.validation_days,
                interval=args.interval,
                log_path=fold_log,
                cache_dir=args.cache_dir,
                start_ms=fold_start_ms,
                end_ms=fold_end_ms,
                context_symbols=context_symbols,
                model_name=args.model,
                model_path=args.model_path or None,
            )
            result["fold"] = fold_number
            result["log"] = str(fold_log)
            result["selection"] = ranked
            result["variant_route"] = variant_route
            if args.symbol_memory:
                _update_symbol_memory(
                    result,
                    symbol_memory,
                    current_fold=fold_number,
                    min_net=args.symbol_memory_min_net,
                    cooldown_folds=args.symbol_memory_cooldown_folds,
                    base_penalty=args.symbol_memory_penalty,
                )
            fold_results.append(result)
        except Exception as exc:  # pragma: no cover - network/data edge
            fold_results.append(
                {
                    "event": "validation_fold_error",
                    "fold": fold_number,
                    "start_ms": fold_start_ms,
                    "end_ms": fold_end_ms,
                    "error": str(exc),
                    "log": str(fold_log),
                    "selection": ranked,
                    "accounts": [],
                }
            )
            print(f"fold_error fold={fold_number} error={exc}")

    aggregate = _aggregate_validation(
        fold_results=fold_results,
        starting_equity=config.starting_equity,
        gate_name=args.gate,
    )
    ensemble = _ensemble_summary(fold_results)
    portfolio = _portfolio_validation_summary(
        fold_results=fold_results,
        starting_equity=config.starting_equity,
        gate_name=args.gate,
    )
    result = {
        "event": "dynamic_highvol_walk_forward_summary",
        "timestamp": time.time(),
        "config": args.config,
        "days_requested": args.days,
        "covered_days": covered_ms / (24 * 60 * 60 * 1000),
        "selection_days": args.selection_days,
        "validation_days": args.validation_days,
        "folds_requested": args.folds,
        "interval": args.interval,
        "selection_interval": args.selection_interval,
        "prediction_model": args.model,
        "prediction_model_path": args.model_path,
        "top_n": args.top_n,
        "min_selected_symbols": min_selected_symbols,
        "candidate_pool": args.candidate_pool,
        "selection_file": args.selection_file,
        "min_current_quote_volume": args.min_current_quote_volume,
        "min_selection_quote_volume": args.min_selection_quote_volume,
        "context_symbols": context_symbols,
        "symbol_memory": {
            "enabled": args.symbol_memory,
            "mode": args.symbol_memory_mode,
            "min_net": args.symbol_memory_min_net,
            "cooldown_folds": args.symbol_memory_cooldown_folds,
            "penalty": args.symbol_memory_penalty,
        },
        "gate_name": args.gate,
        "gate": _validation_gate(args.gate),
        "candidates": candidates,
        "fold_selections": fold_selections,
        "folds": fold_results,
        "accounts": aggregate,
        "ensemble": ensemble,
        "portfolio": portfolio,
        "limitations": [
            "Uses currently tradable Binance USDT-M contracts, so delisted historical contracts are excluded.",
            "Selection is lookahead-safe by fold, but candidate pool is filtered by current liquidity.",
            (
                "Historical derivatives replay is enabled via "
                f"{config.derivatives.history_provider}."
                if config.derivatives.enabled and config.derivatives.history_enabled
                else "Historical replay does not yet include historical derivatives, liquidation, funding, or order-book time series."
            ),
        ],
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_render_report(result), encoding="utf-8")

    print(
        f"summary total_net={ensemble['total_net_pnl']:.2f} "
        f"fees={ensemble['total_fees_paid']:.2f} "
        f"orders={ensemble['total_orders']} "
        f"positive_folds={ensemble['positive_folds']}/{ensemble['folds']}"
    )
    portfolio_status = "PASS" if portfolio["passed"] else "FAIL"
    print(
        f"{portfolio_status} portfolio_score={portfolio['score']:.2f} "
        f"net={portfolio['net_pnl']:.2f} "
        f"active_windows={portfolio['positive_windows']}/"
        f"{portfolio['active_windows']} "
        f"orders={portfolio['orders']} pf={portfolio['profit_factor']:.2f} "
        f"inter_window_dd={portfolio['max_drawdown_pct']:.2%}"
    )
    for account in aggregate:
        status = "PASS" if account["passed"] else "FAIL"
        print(
            f"{status} score={account['score']:.2f} "
            f"{account['variant_name']} net={account['net_pnl']:.2f} "
            f"windows={account['positive_windows']}/{account['windows']} "
            f"orders={account['orders']} pf={account['profit_factor']:.2f} "
            f"dd={account['max_drawdown_pct']:.2%} fees={account['fees_paid']:.2f}"
        )
    print(f"log={log_path}")
    print(f"report={report_path}")


def _candidate_symbols(
    client: BinanceFuturesPublicClient,
    candidate_pool: int,
    min_current_quote_volume: float,
) -> list[str]:
    exchange = client._get_json("/fapi/v1/exchangeInfo", timeout=20)
    tradable = {
        row["symbol"]
        for row in exchange.get("symbols", [])
        if row.get("contractType") == "PERPETUAL"
        and row.get("status") == "TRADING"
        and row.get("quoteAsset") == "USDT"
    }
    tickers = [
        ticker
        for ticker in client.list_24h_tickers()
        if ticker.get("symbol") in tradable
        and ticker.get("symbol") not in DEFAULT_EXCLUDES
        and float(ticker.get("quoteVolume", 0.0) or 0.0) >= min_current_quote_volume
    ]
    tickers.sort(key=lambda row: float(row.get("quoteVolume", 0.0) or 0.0), reverse=True)
    return [ticker["symbol"] for ticker in tickers[:candidate_pool]]


def _rank_high_vol_symbols(
    candles_by_symbol,
    start_ms: int,
    end_ms: int,
    top_n: int,
    min_quote_volume: float,
    selection_days: int,
    excluded_symbols: set[str] | None = None,
    symbol_penalties: dict[str, float] | None = None,
) -> list[dict]:
    min_bars = int(selection_days * 24 * 0.80)
    excluded_symbols = excluded_symbols or set()
    symbol_penalties = symbol_penalties or {}
    ranked = []
    for symbol, candles in candles_by_symbol.items():
        if symbol in excluded_symbols:
            continue
        window = [
            candle
            for candle in candles
            if start_ms <= candle.open_time_ms < end_ms and candle.close > 0
        ]
        if len(window) < min_bars:
            continue
        closes = [candle.close for candle in window]
        returns = [
            math.log(closes[index] / closes[index - 1])
            for index in range(1, len(closes))
            if closes[index - 1] > 0
        ]
        if len(returns) < max(10, min_bars - 1):
            continue
        quote_volume = sum(candle.quote_volume for candle in window)
        if quote_volume < min_quote_volume:
            continue
        realized_vol = statistics.pstdev(returns) * math.sqrt(len(returns))
        highs = [candle.high for candle in window]
        lows = [candle.low for candle in window]
        path = sum(abs(value) for value in returns)
        total_return = math.log(closes[-1] / closes[0]) if closes[0] > 0 else 0.0
        trend_efficiency = abs(total_return) / path if path > 1e-12 else 0.0
        peak = closes[0]
        max_drawdown = 0.0
        for close in closes:
            peak = max(peak, close)
            max_drawdown = max(max_drawdown, (peak - close) / peak if peak else 0.0)
        realized_vol_pct = realized_vol * 100
        range_pct = (max(highs) - min(lows)) / closes[0] * 100
        return_pct = (closes[-1] / closes[0] - 1.0) * 100
        max_drawdown_pct = max_drawdown * 100
        reject_reason = _selection_reject_reason(
            return_pct=return_pct,
            max_drawdown_pct=max_drawdown_pct,
            trend_efficiency=trend_efficiency,
            range_pct=range_pct,
        )
        if reject_reason:
            continue
        raw_selection_score = _selection_score(
            realized_vol_pct=realized_vol_pct,
            range_pct=range_pct,
            return_pct=return_pct,
            max_drawdown_pct=max_drawdown_pct,
            trend_efficiency=trend_efficiency,
            quote_volume=quote_volume,
        )
        memory_penalty = max(0.0, float(symbol_penalties.get(symbol, 0.0) or 0.0))
        selection_score = raw_selection_score - memory_penalty
        ranked.append(
            {
                "symbol": symbol,
                "bars": len(window),
                "realized_vol_pct": realized_vol_pct,
                "range_pct": range_pct,
                "return_pct": return_pct,
                "max_drawdown_pct": max_drawdown_pct,
                "trend_efficiency": trend_efficiency,
                "raw_selection_score": raw_selection_score,
                "memory_penalty": memory_penalty,
                "selection_score": selection_score,
                "quote_volume": quote_volume,
            }
        )
    ranked.sort(
        key=lambda row: (
            row["selection_score"],
            row["realized_vol_pct"],
            row["quote_volume"],
        ),
        reverse=True,
    )
    return ranked[:top_n]


def _active_symbol_memory(
    symbol_memory: dict[str, dict],
    current_fold: int,
    mode: str,
) -> tuple[set[str], dict[str, float]]:
    if not mode:
        return set(), {}

    active = {
        symbol: entry
        for symbol, entry in symbol_memory.items()
        if int(entry.get("until_fold", 0)) >= current_fold
    }
    if mode == "exclude":
        return set(active), {}
    if mode == "penalize":
        return set(), {
            symbol: float(entry.get("penalty", 0.0) or 0.0)
            for symbol, entry in active.items()
        }
    return set(), {}


def _selection_quality_metrics(ranked: list[dict]) -> dict:
    def average(key: str) -> float:
        values = [float(row.get(key, 0.0) or 0.0) for row in ranked]
        return sum(values) / len(values) if values else 0.0

    return {
        "symbol_count": len(ranked),
        "avg_selection_score": average("selection_score"),
        "avg_return_pct": average("return_pct"),
        "avg_trend_efficiency": average("trend_efficiency"),
        "avg_max_drawdown_pct": average("max_drawdown_pct"),
        "avg_range_pct": average("range_pct"),
        "top_trend_efficiency": max(
            [float(row.get("trend_efficiency", 0.0) or 0.0) for row in ranked],
            default=0.0,
        ),
        "positive_return_count": sum(
            1 for row in ranked if float(row.get("return_pct", 0.0) or 0.0) > 0
        ),
    }


def _selection_quality_reject_reason(metrics: dict, config) -> str:
    universe = config.universe
    if universe.selection_no_trade_guard_enabled:
        no_trade_reason = _selection_no_trade_guard_reason(metrics)
        if no_trade_reason:
            return no_trade_reason
    if not universe.selection_quality_gate_enabled:
        return ""
    if (
        universe.selection_min_avg_score > 0
        and metrics["avg_selection_score"] < universe.selection_min_avg_score
    ):
        return (
            "selection_avg_score_below_gate "
            f"({metrics['avg_selection_score']:.2f}<"
            f"{universe.selection_min_avg_score:.2f})"
        )
    if (
        universe.selection_min_avg_return_pct > 0
        and metrics["avg_return_pct"] < universe.selection_min_avg_return_pct
    ):
        return (
            "selection_avg_return_below_gate "
            f"({metrics['avg_return_pct']:.2f}<"
            f"{universe.selection_min_avg_return_pct:.2f})"
        )
    if (
        universe.selection_min_positive_return_count > 0
        and metrics["positive_return_count"]
        < universe.selection_min_positive_return_count
    ):
        return (
            "selection_positive_return_count_below_gate "
            f"({metrics['positive_return_count']}<"
            f"{universe.selection_min_positive_return_count})"
        )
    if (
        universe.selection_max_top_trend_efficiency > 0
        and metrics["top_trend_efficiency"]
        > universe.selection_max_top_trend_efficiency
    ):
        return (
            "selection_top_trend_efficiency_overheated "
            f"({metrics['top_trend_efficiency']:.3f}>"
            f"{universe.selection_max_top_trend_efficiency:.3f})"
        )
    return ""


def _selection_no_trade_guard_reason(metrics: dict) -> str:
    avg_score = float(metrics.get("avg_selection_score", 0.0) or 0.0)
    avg_return = float(metrics.get("avg_return_pct", 0.0) or 0.0)
    avg_efficiency = float(metrics.get("avg_trend_efficiency", 0.0) or 0.0)
    top_efficiency = float(metrics.get("top_trend_efficiency", 0.0) or 0.0)
    positive_returns = int(metrics.get("positive_return_count", 0) or 0)

    false_breadth = (
        50.0 <= avg_score < 58.0
        and avg_return >= 70.0
        and 0.08 <= avg_efficiency < 0.10
        and 0.10 <= top_efficiency < 0.12
        and positive_returns >= 12
    )
    if false_breadth:
        return "selection_no_trade_false_breadth"

    noisy_low_return = (
        20.0 <= avg_score < 24.0
        and 0.0 < avg_return < 5.0
        and top_efficiency >= 0.15
        and positive_returns >= 7
    )
    if noisy_low_return:
        return "selection_no_trade_low_return_dispersion"

    weak_breadth_decline = (
        30.0 <= avg_score <= 45.0
        and -25.0 <= avg_return < -8.0
        and avg_efficiency >= 0.10
        and top_efficiency <= 0.16
        and positive_returns <= 2
    )
    if weak_breadth_decline:
        return "selection_no_trade_weak_breadth_decline"

    hard_decline_low_breadth = (
        avg_return <= -25.0
        and avg_efficiency >= 0.08
        and top_efficiency <= 0.16
        and positive_returns <= 2
    )
    if hard_decline_low_breadth:
        return "selection_no_trade_hard_decline_low_breadth"

    weak_breadth_noise = (
        20.0 <= avg_score < 25.0
        and 10.0 <= avg_return < 25.0
        and avg_efficiency < 0.04
        and top_efficiency < 0.09
        and positive_returns >= 10
    )
    if weak_breadth_noise:
        return "selection_no_trade_weak_breadth_noise"

    late_breakout_crowding = (
        avg_score >= 50.0
        and avg_return >= 70.0
        and avg_efficiency >= 0.08
        and 0.12 <= top_efficiency <= 0.16
        and positive_returns >= 12
    )
    if late_breakout_crowding:
        return "selection_no_trade_late_breakout_crowding"

    return ""


def _selection_variant_route(metrics: dict, config) -> tuple[str, list[str]]:
    universe = config.universe
    core_names = list(config.strategy.active_variant_names)
    breakout_names = list(universe.selection_variant_breakout_names)
    pullback_names = list(universe.selection_variant_pullback_names)
    high_edge_names = list(universe.selection_variant_high_edge_names)
    complementary_names = list(universe.selection_variant_complementary_names)
    if not universe.selection_variant_routing_enabled:
        return "core", core_names
    if breakout_names and _selection_prefers_breakout_variants(metrics):
        return "breakout_high", breakout_names
    if pullback_names and _selection_prefers_pullback_variants(metrics):
        return "pullback_high", pullback_names
    if high_edge_names and _selection_prefers_high_edge_variants(metrics):
        return "high_edge_guard", high_edge_names
    if complementary_names and _selection_prefers_complementary_variants(metrics):
        return "complementary", complementary_names
    return "core", core_names


def _build_selection_routed_variants(
    config,
    accounts: int,
    metrics: dict,
) -> tuple[str, list[tuple[str, object]]]:
    route, variant_names = _selection_variant_route(metrics, config)
    if route == "core":
        return route, build_strategy_variants(config.strategy, accounts)
    strategy = replace(config.strategy, active_variant_names=variant_names)
    return route, build_strategy_variants(strategy, accounts)


def _selection_prefers_complementary_variants(metrics: dict) -> bool:
    avg_score = float(metrics.get("avg_selection_score", 0.0) or 0.0)
    avg_return = float(metrics.get("avg_return_pct", 0.0) or 0.0)
    avg_efficiency = float(metrics.get("avg_trend_efficiency", 0.0) or 0.0)
    top_efficiency = float(metrics.get("top_trend_efficiency", 0.0) or 0.0)
    positive_returns = int(metrics.get("positive_return_count", 0) or 0)

    low_score_clean_rotation = (
        avg_score < 20.0
        and avg_return >= 10.0
        and positive_returns >= 5
        and top_efficiency < 0.08
    )
    broad_directional_rotation = (
        avg_score < 35.0
        and avg_return > 25.0
        and positive_returns >= 10
    )
    controlled_late_trend_rotation = (
        avg_return > 45.0
        and positive_returns >= 12
        and 0.10 <= top_efficiency <= 0.13
        and avg_efficiency < 0.08
    )
    return (
        low_score_clean_rotation
        or broad_directional_rotation
        or controlled_late_trend_rotation
    )


def _selection_prefers_breakout_variants(metrics: dict) -> bool:
    avg_score = float(metrics.get("avg_selection_score", 0.0) or 0.0)
    avg_return = float(metrics.get("avg_return_pct", 0.0) or 0.0)
    avg_efficiency = float(metrics.get("avg_trend_efficiency", 0.0) or 0.0)
    top_efficiency = float(metrics.get("top_trend_efficiency", 0.0) or 0.0)
    positive_returns = int(metrics.get("positive_return_count", 0) or 0)
    return (
        avg_score >= 50.0
        and avg_return >= 70.0
        and avg_efficiency >= 0.08
        and 0.12 <= top_efficiency <= 0.16
        and positive_returns >= 12
    )


def _selection_prefers_pullback_variants(metrics: dict) -> bool:
    avg_score = float(metrics.get("avg_selection_score", 0.0) or 0.0)
    avg_return = float(metrics.get("avg_return_pct", 0.0) or 0.0)
    avg_efficiency = float(metrics.get("avg_trend_efficiency", 0.0) or 0.0)
    top_efficiency = float(metrics.get("top_trend_efficiency", 0.0) or 0.0)
    positive_returns = int(metrics.get("positive_return_count", 0) or 0)
    return (
        40.0 <= avg_score < 50.0
        and avg_return >= 55.0
        and avg_efficiency < 0.08
        and top_efficiency < 0.10
        and positive_returns >= 12
    )


def _selection_prefers_high_edge_variants(metrics: dict) -> bool:
    avg_score = float(metrics.get("avg_selection_score", 0.0) or 0.0)
    avg_return = float(metrics.get("avg_return_pct", 0.0) or 0.0)
    avg_efficiency = float(metrics.get("avg_trend_efficiency", 0.0) or 0.0)
    top_efficiency = float(metrics.get("top_trend_efficiency", 0.0) or 0.0)
    positive_returns = int(metrics.get("positive_return_count", 0) or 0)
    broad_exhaustion = (
        50.0 <= avg_score < 58.0
        and avg_return >= 70.0
        and 0.08 <= avg_efficiency < 0.10
        and 0.10 <= top_efficiency < 0.12
        and positive_returns >= 12
    )
    few_leaders_in_decline = (
        30.0 <= avg_score <= 45.0
        and -25.0 <= avg_return < -8.0
        and avg_efficiency >= 0.10
        and top_efficiency <= 0.16
        and positive_returns <= 2
    )
    low_return_high_dispersion = (
        20.0 <= avg_score < 24.0
        and 0.0 < avg_return < 5.0
        and top_efficiency >= 0.15
        and positive_returns >= 7
    )
    weak_breadth_noise = (
        20.0 <= avg_score < 25.0
        and 10.0 <= avg_return < 25.0
        and avg_efficiency < 0.04
        and top_efficiency < 0.09
        and positive_returns >= 10
    )
    return (
        broad_exhaustion
        or few_leaders_in_decline
        or low_return_high_dispersion
        or weak_breadth_noise
    )


def _update_symbol_memory(
    fold_result: dict,
    symbol_memory: dict[str, dict],
    current_fold: int,
    min_net: float,
    cooldown_folds: int,
    base_penalty: float,
) -> None:
    if cooldown_folds <= 0:
        return
    symbol_pnl: dict[str, float] = {}
    for account in fold_result.get("accounts", []):
        for symbol, pnl in account.get("by_symbol_net_pnl", {}).items():
            symbol_pnl[symbol] = symbol_pnl.get(symbol, 0.0) + float(pnl)
    for symbol, pnl in symbol_pnl.items():
        if pnl <= min_net:
            threshold = max(abs(min_net), 1.0)
            severity = min(2.5, abs(pnl) / threshold)
            penalty = max(0.0, base_penalty) * severity
            existing = symbol_memory.get(symbol, {})
            existing_until = int(existing.get("until_fold", 0) or 0)
            existing_penalty = (
                float(existing.get("penalty", 0.0) or 0.0)
                if existing_until >= current_fold
                else 0.0
            )
            symbol_memory[symbol] = {
                "until_fold": max(existing_until, current_fold + cooldown_folds),
                "penalty": max(existing_penalty, penalty),
                "last_net_pnl": pnl,
                "last_updated_fold": current_fold,
            }


def _selection_reject_reason(
    return_pct: float,
    max_drawdown_pct: float,
    trend_efficiency: float,
    range_pct: float,
) -> str:
    if trend_efficiency < 0.05 and max_drawdown_pct > 30.0:
        return "low_efficiency_high_drawdown"
    if trend_efficiency < 0.08 and max_drawdown_pct > 40.0:
        return "weak_trend_deep_drawdown"
    if return_pct < -8.0 and trend_efficiency < 0.10:
        return "weak_trend_decline"
    if max_drawdown_pct > 60.0 and trend_efficiency < 0.14:
        return "deep_drawdown_without_clean_trend"
    if return_pct > 120.0 and max_drawdown_pct > 30.0 and trend_efficiency < 0.22:
        return "exhausted_pump_unstable"
    if return_pct > 300.0 and max_drawdown_pct > 55.0:
        return "blowoff_reversal_risk"
    if range_pct > 450.0 and max_drawdown_pct > 50.0:
        return "unstable_extreme_range"
    return ""


def _selection_score(
    realized_vol_pct: float,
    range_pct: float,
    return_pct: float,
    max_drawdown_pct: float,
    trend_efficiency: float,
    quote_volume: float,
) -> float:
    liquidity_score = math.log10(max(quote_volume, 10.0)) * 1.0
    controlled_volatility = min(realized_vol_pct, 85.0) * 0.42 + min(range_pct, 180.0) * 0.18
    directional_quality = min(abs(return_pct), 80.0) * 0.10 * min(1.0, trend_efficiency / 0.12)
    efficiency_score = min(trend_efficiency, 0.35) * 95.0
    drawdown_penalty = (
        max(0.0, max_drawdown_pct - 35.0) * 0.35
        + max(0.0, max_drawdown_pct - 55.0) * 1.20
    )
    collapse_penalty = max(0.0, -return_pct - 8.0) * 0.55
    chop_penalty = (
        max(0.0, 0.10 - trend_efficiency) * 90.0
        + max(0.0, 0.06 - trend_efficiency) * 220.0
    )
    exhaustion_penalty = (
        max(0.0, return_pct - 180.0) * 0.15
        + max(0.0, range_pct - 220.0) * 0.08
    )
    return (
        controlled_volatility
        + directional_quality
        + efficiency_score
        + liquidity_score
        - drawdown_penalty
        - collapse_penalty
        - chop_penalty
        - exhaustion_penalty
    )


def _ensemble_summary(fold_results: list[dict]) -> dict:
    folds = []
    symbol_pnl = {}
    for fold in fold_results:
        accounts = fold.get("accounts", [])
        net = sum(float(account.get("net_pnl", 0.0)) for account in accounts)
        fees = sum(float(account.get("fees_paid", 0.0)) for account in accounts)
        orders = sum(int(account.get("orders", 0)) for account in accounts)
        long_orders = sum(int(account.get("long_orders", 0)) for account in accounts)
        short_orders = sum(int(account.get("short_orders", 0)) for account in accounts)
        for account in accounts:
            for symbol, pnl in account.get("by_symbol_net_pnl", {}).items():
                symbol_pnl[symbol] = symbol_pnl.get(symbol, 0.0) + float(pnl)
        folds.append(
            {
                "fold": fold.get("fold"),
                "net_pnl": net,
                "fees_paid": fees,
                "orders": orders,
                "long_orders": long_orders,
                "short_orders": short_orders,
                "positive_accounts": sum(
                    1 for account in accounts if float(account.get("net_pnl", 0.0)) > 0
                ),
                "accounts": len(accounts),
            }
        )
    return {
        "folds": len(folds),
        "positive_folds": sum(1 for fold in folds if fold["net_pnl"] > 0),
        "total_net_pnl": sum(fold["net_pnl"] for fold in folds),
        "total_fees_paid": sum(fold["fees_paid"] for fold in folds),
        "total_orders": sum(fold["orders"] for fold in folds),
        "total_long_orders": sum(fold["long_orders"] for fold in folds),
        "total_short_orders": sum(fold["short_orders"] for fold in folds),
        "folds_detail": folds,
        "symbol_net_pnl": dict(
            sorted(symbol_pnl.items(), key=lambda item: item[1], reverse=True)
        ),
    }


def _portfolio_validation_summary(
    fold_results: list[dict],
    starting_equity: float,
    gate_name: str,
) -> dict:
    """Score the bot as it is actually intended to run: as a variant portfolio."""
    fold_rows = []
    symbol_pnl: dict[str, float] = {}
    max_accounts = 0
    for fold in fold_results:
        accounts = fold.get("accounts", [])
        max_accounts = max(max_accounts, len(accounts))
        net = sum(float(account.get("net_pnl", 0.0)) for account in accounts)
        fees = sum(float(account.get("fees_paid", 0.0)) for account in accounts)
        gross_profit = sum(float(account.get("gross_profit", 0.0)) for account in accounts)
        gross_loss = sum(float(account.get("gross_loss", 0.0)) for account in accounts)
        orders = sum(int(account.get("orders", 0)) for account in accounts)
        long_orders = sum(int(account.get("long_orders", 0)) for account in accounts)
        short_orders = sum(int(account.get("short_orders", 0)) for account in accounts)
        for account in accounts:
            for symbol, pnl in account.get("by_symbol_net_pnl", {}).items():
                symbol_pnl[symbol] = symbol_pnl.get(symbol, 0.0) + float(pnl)
        fold_rows.append(
            {
                "fold": fold.get("fold"),
                "active": orders > 0,
                "net_pnl": net,
                "fees_paid": fees,
                "gross_profit": gross_profit,
                "gross_loss": gross_loss,
                "orders": orders,
                "long_orders": long_orders,
                "short_orders": short_orders,
                "accounts": len(accounts),
            }
        )

    active_rows = [row for row in fold_rows if row["active"]]
    active_windows = len(active_rows)
    positive_windows = sum(1 for row in active_rows if row["net_pnl"] > 0)
    positive_window_rate = (
        positive_windows / active_windows
        if active_windows
        else 0.0
    )
    portfolio_starting_equity = starting_equity * max(1, max_accounts)
    equity = portfolio_starting_equity
    peak_equity = equity
    max_drawdown_pct = 0.0
    for row in active_rows:
        equity += row["net_pnl"]
        peak_equity = max(peak_equity, equity)
        if peak_equity > 0:
            max_drawdown_pct = max(
                max_drawdown_pct,
                (peak_equity - equity) / peak_equity,
            )

    net_pnl = sum(row["net_pnl"] for row in active_rows)
    gross_profit = sum(row["gross_profit"] for row in active_rows)
    gross_loss = sum(row["gross_loss"] for row in active_rows)
    orders = sum(row["orders"] for row in active_rows)
    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else math.inf
        if gross_profit > 0
        else 0.0
    )
    max_symbol_profit_contribution = _max_symbol_profit_contribution(symbol_pnl)
    gate = _validation_gate(gate_name)
    passed = (
        active_windows >= gate["min_valid_windows"]
        and net_pnl > 0
        and orders >= gate["min_orders"]
        and positive_window_rate >= gate["min_positive_window_rate"]
        and profit_factor >= gate["min_profit_factor"]
        and max_drawdown_pct <= gate["max_drawdown_pct"]
        and max_symbol_profit_contribution
        <= gate["max_symbol_profit_contribution"]
    )
    score = _validation_score(
        net_pnl=net_pnl,
        starting_equity=portfolio_starting_equity,
        positive_window_rate=positive_window_rate,
        profit_factor=profit_factor,
        max_drawdown_pct=max_drawdown_pct,
        orders=orders,
        max_symbol_profit_contribution=max_symbol_profit_contribution,
        passed=passed,
    )
    return {
        "score": score,
        "passed": passed,
        "gate_name": gate_name,
        "starting_equity": portfolio_starting_equity,
        "accounts": max_accounts,
        "folds": len(fold_rows),
        "active_windows": active_windows,
        "no_trade_windows": len(fold_rows) - active_windows,
        "positive_windows": positive_windows,
        "positive_window_rate": positive_window_rate,
        "net_pnl": net_pnl,
        "fees_paid": sum(row["fees_paid"] for row in active_rows),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor,
        "orders": orders,
        "long_orders": sum(row["long_orders"] for row in active_rows),
        "short_orders": sum(row["short_orders"] for row in active_rows),
        "max_drawdown_pct": max_drawdown_pct,
        "drawdown_basis": "inter_window_closed_pnl",
        "max_symbol_profit_contribution": max_symbol_profit_contribution,
        "folds_detail": fold_rows,
    }


def _render_report(result: dict) -> str:
    lines = [
        "# High-Volatility 1Y Walk-Forward Validation",
        "",
        f"Generated: {_iso(int(result['timestamp'] * 1000))}",
        "",
        "## Setup",
        "",
        f"- Config: `{result['config']}`",
        f"- Covered days: {result['covered_days']:.0f}",
        f"- Fold design: previous {result['selection_days']} days select symbols, next {result['validation_days']} days validate",
        f"- Folds: {len(result['folds'])}",
        f"- Candle interval: `{result['interval']}`",
        f"- Prediction model: `{result.get('prediction_model', 'simple')}`",
        f"- Accounts: {len(result['accounts'])}",
        f"- Gate: `{result['gate_name']}`",
        f"- Top-N symbols per fold: {result['top_n']}",
        f"- Minimum selected symbols per fold: {result.get('min_selected_symbols', result['top_n'])}",
        f"- Context symbols: {', '.join(result.get('context_symbols') or []) or 'none'}",
        "",
        "Limitations:",
        "",
    ]
    lines.extend(f"- {item}" for item in result["limitations"])
    ensemble = result["ensemble"]
    lines.extend(
        [
            "",
            "## Ensemble Result",
            "",
            f"- Total net PnL: {ensemble['total_net_pnl']:.2f}U",
            f"- Positive folds: {ensemble['positive_folds']}/{ensemble['folds']}",
            f"- Orders: {ensemble['total_orders']} "
            f"(long {ensemble['total_long_orders']}, short {ensemble['total_short_orders']})",
            f"- Fees: {ensemble['total_fees_paid']:.2f}U",
            "",
            "| Fold | Net PnL | Positive Accounts | Orders | Long | Short | Fees |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for fold in ensemble["folds_detail"]:
        lines.append(
            f"| {fold['fold']} | {fold['net_pnl']:.2f}U | "
            f"{fold['positive_accounts']}/{fold['accounts']} | "
            f"{fold['orders']} | {fold['long_orders']} | {fold['short_orders']} | "
            f"{fold['fees_paid']:.2f}U |"
        )
    portfolio = result.get("portfolio")
    if portfolio:
        verdict = "PASS" if portfolio["passed"] else "FAIL"
        lines.extend(
            [
                "",
                "## Portfolio Validation",
                "",
                f"- Verdict: {verdict}",
                f"- Score: {portfolio['score']:.2f}",
                f"- Net PnL: {portfolio['net_pnl']:.2f}U "
                f"on {portfolio['starting_equity']:.2f}U starting equity",
                f"- Active windows: {portfolio['positive_windows']}/"
                f"{portfolio['active_windows']} positive "
                f"({portfolio['positive_window_rate']:.2%}); "
                f"no-trade windows: {portfolio['no_trade_windows']}",
                f"- Profit factor: {_fmt_float(portfolio['profit_factor'])}",
                f"- Max drawdown: {portfolio['max_drawdown_pct']:.2%} "
                f"({portfolio['drawdown_basis']})",
                f"- Max symbol profit contribution: "
                f"{portfolio['max_symbol_profit_contribution']:.2%}",
            ]
        )
    lines.extend(
        [
            "",
            "## Strategy Variants",
            "",
            "| Variant | Verdict | Score | Net PnL | Windows | Orders | Profit Factor | Max DD | Fees |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for account in result["accounts"]:
        verdict = "PASS" if account["passed"] else "FAIL"
        lines.append(
            f"| {account['variant_name']} | {verdict} | {account['score']:.2f} | "
            f"{account['net_pnl']:.2f}U | {account['positive_windows']}/{account['windows']} | "
            f"{account['orders']} | {_fmt_float(account['profit_factor'])} | "
            f"{account['max_drawdown_pct']:.2%} | {account['fees_paid']:.2f}U |"
        )
    lines.extend(
        [
            "",
            "## Symbol PnL",
            "",
            "| Symbol | Net PnL |",
            "|---|---:|",
        ]
    )
    for symbol, pnl in ensemble["symbol_net_pnl"].items():
        lines.append(f"| {symbol} | {pnl:.2f}U |")
    lines.extend(
        [
            "",
            "## Fold Selections",
            "",
            "| Fold | Validation Window | Route | Selected Symbols |",
            "|---:|---|---|---|",
        ]
    )
    for fold in result["fold_selections"]:
        lines.append(
            f"| {fold['fold']} | {_iso(fold['validation_start_ms'])}.."
            f"{_iso(fold['validation_end_ms'])} | "
            f"{fold.get('variant_route', 'core')} | "
            f"{', '.join(fold['symbols'])} |"
        )
    return "\n".join(lines) + "\n"


def _fmt_float(value: float) -> str:
    if math.isinf(value):
        return "inf"
    return f"{value:.2f}"


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def _parse_end_date_ms(value: str) -> int:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(f"Invalid --end-date {value!r}; expected YYYY-MM-DD") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.astimezone(timezone.utc).timestamp() * 1000)


def _load_candidate_symbols(path: str) -> list[str]:
    raw = Path(path).read_text(encoding="utf-8")
    symbols: list[str]
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        symbols = [
            item.strip().upper()
            for item in raw.replace("\n", ",").split(",")
            if item.strip()
        ]
    else:
        if isinstance(parsed, dict):
            parsed = parsed.get("candidates", [])
        if not isinstance(parsed, list):
            raise SystemExit(
                f"Invalid --candidate-file {path!r}; expected a list or summary JSON."
            )
        symbols = [str(item).strip().upper() for item in parsed if str(item).strip()]

    deduped = list(dict.fromkeys(symbols))
    if not deduped:
        raise SystemExit(f"Candidate file {path!r} did not contain any symbols.")
    return deduped


def _load_fold_selections(path: str) -> dict[int, dict]:
    raw = Path(path).read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Invalid --selection-file {path!r}; expected summary JSON."
        ) from exc
    if not isinstance(parsed, dict) or not isinstance(
        parsed.get("fold_selections"),
        list,
    ):
        raise SystemExit(
            f"Invalid --selection-file {path!r}; missing fold_selections list."
        )

    selections: dict[int, dict] = {}
    for row in parsed["fold_selections"]:
        if not isinstance(row, dict):
            continue
        fold = int(row.get("fold", 0) or 0)
        if fold <= 0:
            continue
        ranking = row.get("ranking")
        if isinstance(ranking, list) and ranking:
            normalized = [
                dict(item)
                for item in ranking
                if isinstance(item, dict) and str(item.get("symbol", "")).strip()
            ]
        else:
            normalized = [
                {"symbol": str(symbol).strip().upper()}
                for symbol in row.get("symbols", [])
                if str(symbol).strip()
            ]
        if not normalized:
            continue
        for item in normalized:
            item["symbol"] = str(item["symbol"]).strip().upper()
        selections[fold] = {
            "symbols": [item["symbol"] for item in normalized],
            "ranking": normalized,
        }

    if not selections:
        raise SystemExit(
            f"Selection file {path!r} did not contain any usable fold selections."
        )
    return selections


if __name__ == "__main__":
    main()
