#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from bitchange.cli import build_strategy_variants
from bitchange.core.config import load_config
from bitchange.research.backtest import run_walk_forward_validation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a small walk-forward parameter search without lookahead."
    )
    parser.add_argument("--config", default="configs/real_paper_guard90_model_iter.toml")
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--validation-days", type=int, default=3)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--accounts", type=int, default=10)
    parser.add_argument("--gate", default="90")
    parser.add_argument("--cache-dir", default="runs/cache")
    parser.add_argument("--output", default="runs/param_search_latest.json")
    args = parser.parse_args()

    base_config = load_config(args.config)
    symbols = [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
    presets = _presets(base_config.strategy)
    rows = []
    stamp = int(time.time())
    for index, strategy in enumerate(presets, start=1):
        config = replace(base_config, strategy=strategy)
        variants = build_strategy_variants(strategy, args.accounts)
        log_path = Path(args.output).with_suffix("") / f"preset_{index:02d}.json"
        print(f"preset={index}/{len(presets)} variants={','.join(name for name, _ in variants)}")
        result = run_walk_forward_validation(
            config=config,
            symbols=symbols,
            variants=variants,
            days=args.days,
            interval=args.interval,
            validation_days=args.validation_days,
            folds=args.folds,
            log_path=log_path,
            cache_dir=args.cache_dir,
            gate_name=args.gate,
        )
        score = _portfolio_score(result)
        rows.append(
            {
                "preset": index,
                "score": score,
                "params": _changed_params(base_config.strategy, strategy),
                "accounts": result["accounts"],
                "log": str(log_path),
            }
        )
        print(f"preset={index} score={score:.2f}")

    rows.sort(key=lambda row: row["score"], reverse=True)
    payload = {
        "event": "strategy_param_search",
        "timestamp": stamp,
        "symbols": symbols,
        "days": args.days,
        "validation_days": args.validation_days,
        "folds": args.folds,
        "interval": args.interval,
        "rows": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best_score={rows[0]['score']:.2f} best_params={rows[0]['params']}")
    print(f"output={output}")


def _presets(base):
    active = [
        "confirmed_breakout",
        "high_edge_only",
        "strict_trend",
        "balanced_more_entries",
    ]
    return [
        replace(base, active_variant_names=active),
        replace(
            base,
            active_variant_names=active,
            min_opportunity_score=max(base.min_opportunity_score, 64.0),
            fee_aware_min_reward_to_cost=max(base.fee_aware_min_reward_to_cost, 8.0),
        ),
        replace(
            base,
            active_variant_names=active,
            min_opportunity_score=max(base.min_opportunity_score, 68.0),
            dynamic_chop_score_add=max(base.dynamic_chop_score_add, 8.0),
            dynamic_low_quality_score_add=max(base.dynamic_low_quality_score_add, 5.0),
        ),
        replace(
            base,
            active_variant_names=["confirmed_breakout", "high_edge_only", "strict_trend"],
            account_drawdown_soft_pct=0.025,
            account_drawdown_hard_pct=0.055,
            account_drawdown_min_risk_multiplier=0.35,
            account_drawdown_score_add=6.0,
        ),
        replace(
            base,
            active_variant_names=["confirmed_breakout", "high_edge_only"],
            min_opportunity_score=max(base.min_opportunity_score, 70.0),
            fee_aware_min_reward_to_cost=max(base.fee_aware_min_reward_to_cost, 10.0),
            rolling_symbol_quality_enabled=True,
            symbol_quality_min_trades=3,
            symbol_quality_lookback_trades=5,
            symbol_quality_min_net_pnl=-6.0,
            symbol_quality_min_win_rate=0.25,
            symbol_quality_cooldown_seconds=24 * 60 * 60,
        ),
    ]


def _portfolio_score(result: dict) -> float:
    accounts = result.get("accounts", [])
    if not accounts:
        return -1e9
    net = sum(float(row.get("net_pnl", 0.0)) for row in accounts)
    fees = sum(float(row.get("fees_paid", 0.0)) for row in accounts)
    orders = sum(int(row.get("orders", 0)) for row in accounts)
    max_dd = max(float(row.get("max_drawdown_pct", 0.0)) for row in accounts)
    positive_rate = sum(float(row.get("positive_window_rate", 0.0)) for row in accounts) / len(accounts)
    return net - fees * 0.15 - max_dd * 5000.0 + positive_rate * 250.0 - max(0, orders - 5000) * 0.05


def _changed_params(base, candidate) -> dict:
    keys = [
        "active_variant_names",
        "min_opportunity_score",
        "fee_aware_min_reward_to_cost",
        "dynamic_chop_score_add",
        "dynamic_low_quality_score_add",
        "account_drawdown_soft_pct",
        "account_drawdown_hard_pct",
        "account_drawdown_min_risk_multiplier",
        "account_drawdown_score_add",
        "rolling_symbol_quality_enabled",
        "symbol_quality_min_trades",
        "symbol_quality_lookback_trades",
        "symbol_quality_min_net_pnl",
        "symbol_quality_min_win_rate",
        "symbol_quality_cooldown_seconds",
    ]
    return {
        key: getattr(candidate, key)
        for key in keys
        if getattr(candidate, key) != getattr(base, key)
    }


if __name__ == "__main__":
    main()

