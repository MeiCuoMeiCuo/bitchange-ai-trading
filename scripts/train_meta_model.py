#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from bitchange.cli import build_strategy_variants
from bitchange.connectors.derivatives_history import fetch_derivatives_replay
from bitchange.core.config import load_config
from bitchange.core.types import MarketSnapshot
from bitchange.models.meta import META_FEATURE_NAMES, build_meta_features
from bitchange.models.simple import FeatureBuilder, SimplePredictionModel
from bitchange.research.backtest import fetch_binance_candles
from bitchange.strategy.coordinator import StrategyCoordinator
from bitchange.strategy.opportunity import OpportunityScorer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a lightweight meta-label model for candidate trade filtering."
    )
    parser.add_argument("--config", default="configs/real_paper_guard90_1h_target50.toml")
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--horizon-bars", type=int, default=12)
    parser.add_argument("--min-label-return", type=float, default=0.003)
    parser.add_argument("--label-mode", default="barrier", choices=["barrier", "close"])
    parser.add_argument("--variant", default="high_edge_only")
    parser.add_argument("--cache-dir", default="runs/cache")
    parser.add_argument(
        "--derivatives-history-provider",
        default="",
        choices=["", "none", "auto", "binance", "coinalyze"],
        help=(
            "Historical derivatives source. Empty means use config if "
            "[derivatives].history_enabled=true, otherwise none."
        ),
    )
    parser.add_argument("--derivatives-period", default="")
    parser.add_argument("--output", default="models/meta_model_latest.json")
    args = parser.parse_args()

    config = load_config(args.config)
    variants = dict(build_strategy_variants(config.strategy, 10))
    strategy = variants.get(args.variant, config.strategy)
    coordinator = StrategyCoordinator(
        config=strategy,
        default_risk_fraction=config.risk.max_risk_per_trade_fraction,
        max_leverage=config.risk.max_leverage,
    )
    opportunity_scorer = (
        OpportunityScorer(strategy) if strategy.opportunity_scoring_enabled else None
    )
    prediction_model = SimplePredictionModel()
    feature_builder = FeatureBuilder(base_exchange=config.base_exchange)

    symbols = [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - args.days * 24 * 60 * 60 * 1000
    candles_by_symbol = fetch_binance_candles(
        symbols=symbols,
        interval=args.interval,
        start_ms=start_ms,
        end_ms=end_ms,
        cache_dir=args.cache_dir,
    )
    derivatives_provider = args.derivatives_history_provider
    if derivatives_provider == "":
        derivatives_provider = (
            config.derivatives.history_provider
            if config.derivatives.history_enabled
            else "none"
        )
    derivatives_replay = None
    if derivatives_provider != "none":
        derivatives_replay = fetch_derivatives_replay(
            symbols=symbols,
            period=args.derivatives_period or config.derivatives.period or args.interval,
            start_ms=start_ms,
            end_ms=end_ms,
            cache_dir=config.derivatives.history_cache_dir,
            provider=derivatives_provider,
            limit=config.derivatives.limit,
            max_staleness_seconds=config.derivatives.history_max_staleness_seconds,
            coinalyze_api_key_env=config.derivatives.coinalyze_api_key_env,
        )
        print(
            "derivatives_replay="
            f"{json.dumps(derivatives_replay.coverage(), ensure_ascii=False)}"
        )
    rows = []
    costs = 2.0 * (config.simulation.fee_rate + config.simulation.slippage_rate)
    label_threshold = args.min_label_return + costs
    for symbol in symbols:
        candles = candles_by_symbol.get(symbol, [])
        closes = [candle.close for candle in candles]
        for index, candle in enumerate(candles):
            future_index = index + args.horizon_bars
            if future_index >= len(candles):
                break
            snapshot = MarketSnapshot(
                exchange=config.base_exchange,
                symbol=symbol,
                timestamp=candle.timestamp,
                bid=candle.close,
                ask=candle.close,
                last=candle.close,
                bid_size=candle.volume,
                ask_size=candle.volume,
                volume_24h=candle.quote_volume,
            )
            features = feature_builder.build(symbol, [snapshot])
            prediction = prediction_model.predict(features)
            intent = coordinator.create_intent(prediction, features)
            derivatives_snapshot = (
                derivatives_replay.snapshot(symbol, candle.open_time_ms)
                if derivatives_replay is not None
                else None
            )
            if opportunity_scorer is not None:
                intent = opportunity_scorer.apply(
                    intent,
                    features,
                    prediction,
                    derivatives_snapshot,
                )
            if intent.action.value == "HOLD":
                continue

            values = build_meta_features(
                features,
                prediction,
                intent,
                derivatives_snapshot,
            )
            direction = values[0]
            if candle.close <= 0 or closes[future_index] <= 0:
                continue
            if args.label_mode == "barrier":
                label, future_return, label_reason = _barrier_label(
                    candles=candles,
                    index=index,
                    horizon_bars=args.horizon_bars,
                    direction=direction,
                    entry_price=candle.close,
                    stop_loss_pct=intent.stop_loss_pct,
                    target_return=intent.take_profit_pct,
                    fallback_threshold=label_threshold,
                )
            else:
                future_return = math.log(closes[future_index] / candle.close) * direction
                label = 1 if future_return >= label_threshold else 0
                label_reason = "close_return"
            rows.append(
                {
                    "timestamp": candle.close_time_ms,
                    "symbol": symbol,
                    "features": values,
                    "label": label,
                    "future_return": future_return,
                    "label_reason": label_reason,
                }
            )

    if len(rows) < 200:
        raise SystemExit(f"Not enough candidate rows to train: {len(rows)}")

    rows.sort(key=lambda item: item["timestamp"])
    X = np.array([row["features"] for row in rows], dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=1_000.0, neginf=-1_000.0)
    X = np.clip(X, -1_000.0, 1_000.0)
    y = np.array([row["label"] for row in rows], dtype=float)
    split = max(1, int(len(rows) * 0.75))
    split = min(split, len(rows) - 1)
    X_train, X_valid = X[:split], X[split:]
    y_train, y_valid = y[:split], y[split:]

    mean = np.nan_to_num(X_train.mean(axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.nan_to_num(X_train.std(axis=0), nan=1.0, posinf=1.0, neginf=1.0)
    scale[scale < 1e-9] = 1.0
    X_train_n = np.nan_to_num(
        np.clip((X_train - mean) / scale, -8.0, 8.0),
        nan=0.0,
        posinf=8.0,
        neginf=-8.0,
    )
    X_valid_n = np.nan_to_num(
        np.clip((X_valid - mean) / scale, -8.0, 8.0),
        nan=0.0,
        posinf=8.0,
        neginf=-8.0,
    )
    weights, bias = _fit_logistic(X_train_n, y_train)
    train_prob = _predict(X_train_n, weights, bias)
    valid_prob = _predict(X_valid_n, weights, bias)
    threshold, threshold_metrics = _choose_threshold(valid_prob, y_valid)

    metrics = {
        "rows": len(rows),
        "train_rows": int(len(y_train)),
        "valid_rows": int(len(y_valid)),
        "positive_rate": float(y.mean()),
        "train_auc": _auc(train_prob, y_train),
        "valid_auc": _auc(valid_prob, y_valid),
        "threshold_metrics": threshold_metrics,
        "label_threshold": label_threshold,
        "horizon_bars": args.horizon_bars,
        "label_mode": args.label_mode,
        "interval": args.interval,
        "symbols": symbols,
        "variant": args.variant,
        "derivatives_provider": derivatives_provider,
        "derivatives_coverage": (
            derivatives_replay.coverage() if derivatives_replay is not None else None
        ),
    }
    metrics["promotion_gate"] = _promotion_gate(metrics)
    payload = {
        "model_type": "linear_logistic_meta_label",
        "feature_names": META_FEATURE_NAMES,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "bias": float(bias),
        "threshold": float(threshold),
        "metrics": metrics,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"saved={output} rows={len(rows)} pos_rate={metrics['positive_rate']:.3f} "
        f"valid_auc={metrics['valid_auc']:.3f} threshold={threshold:.3f} "
        f"precision={threshold_metrics['precision']:.3f} "
        f"recall={threshold_metrics['recall']:.3f} "
        f"coverage={threshold_metrics['coverage']:.3f} "
        f"promotable={metrics['promotion_gate']['promotable']}"
    )


def _fit_logistic(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0)
    weights = np.zeros(X.shape[1], dtype=float)
    positive_rate = min(0.95, max(0.05, float(y.mean())))
    bias = math.log(positive_rate / (1.0 - positive_rate))
    lr = 0.01
    l2 = 0.01
    for _ in range(800):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            z = X @ weights + bias
        z = np.nan_to_num(z, nan=0.0, posinf=35.0, neginf=-35.0)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))
        err = p - y
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            grad_w = (X.T @ err) / len(y) + l2 * weights
        grad_w = np.clip(np.nan_to_num(grad_w, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        grad_b = float(err.mean())
        weights -= lr * grad_w
        bias -= lr * grad_b
        weights = np.nan_to_num(weights, nan=0.0, posinf=10.0, neginf=-10.0)
        weights = np.clip(weights, -10.0, 10.0)
    return weights, bias


def _predict(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0)
    weights = np.clip(
        np.nan_to_num(weights, nan=0.0, posinf=10.0, neginf=-10.0),
        -10.0,
        10.0,
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        z = X @ weights + bias
    z = np.nan_to_num(z, nan=0.0, posinf=35.0, neginf=-35.0)
    return np.nan_to_num(
        1.0 / (1.0 + np.exp(-np.clip(z, -35, 35))),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )


def _choose_threshold(prob: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
    best_threshold = 0.58
    best_score = -1.0
    best_metrics = _threshold_metrics(prob, y, best_threshold)
    for threshold in np.linspace(0.45, 0.80, 36):
        metrics = _threshold_metrics(prob, y, float(threshold))
        precision = metrics["precision"]
        if precision < 0.52 or metrics["coverage"] < 0.03:
            continue
        score = precision * 0.60 + metrics["recall"] * 0.25 + metrics["coverage"] * 0.15
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
            best_metrics = metrics
    if best_score < 0:
        for threshold in np.linspace(0.45, 0.70, 26):
            metrics = _threshold_metrics(prob, y, float(threshold))
            if metrics["coverage"] < 0.05:
                continue
            score = metrics["precision"] * 0.70 + metrics["recall"] * 0.20
            if score > best_score:
                best_score = score
                best_threshold = float(threshold)
                best_metrics = metrics
    return best_threshold, best_metrics


def _threshold_metrics(prob: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    pred = prob >= threshold
    selected = int(pred.sum())
    true_positive = int(((pred == 1) & (y == 1)).sum())
    positives = int((y == 1).sum())
    return {
        "threshold": threshold,
        "coverage": selected / len(y) if len(y) else 0.0,
        "precision": true_positive / selected if selected else 0.0,
        "recall": true_positive / positives if positives else 0.0,
        "selected": selected,
    }


def _promotion_gate(metrics: dict) -> dict:
    threshold_metrics = metrics.get("threshold_metrics", {})
    reasons = []
    if float(metrics.get("valid_auc", 0.0)) < 0.53:
        reasons.append("valid_auc_below_0.53")
    if float(threshold_metrics.get("precision", 0.0)) < max(
        0.52,
        float(metrics.get("positive_rate", 0.0)) + 0.08,
    ):
        reasons.append("precision_not_better_than_base_rate")
    if float(threshold_metrics.get("coverage", 0.0)) < 0.03:
        reasons.append("coverage_below_3pct")
    return {
        "promotable": not reasons,
        "reasons": reasons,
    }


def _auc(prob: np.ndarray, y: np.ndarray) -> float:
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    if positives == 0 or negatives == 0:
        return 0.5
    order = np.argsort(prob)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(prob) + 1)
    rank_sum_positive = float(ranks[y == 1].sum())
    return (rank_sum_positive - positives * (positives + 1) / 2) / (positives * negatives)


def _barrier_label(
    candles,
    index: int,
    horizon_bars: int,
    direction: float,
    entry_price: float,
    stop_loss_pct: float,
    target_return: float,
    fallback_threshold: float,
) -> tuple[int, float, str]:
    if entry_price <= 0:
        return 0, 0.0, "invalid_entry"
    future = candles[index + 1:index + horizon_bars + 1]
    best_return = -1.0
    last_close = entry_price
    for candle in future:
        last_close = candle.close
        if direction > 0:
            adverse = (candle.low / entry_price) - 1.0
            favorable = (candle.high / entry_price) - 1.0
        else:
            adverse = (entry_price / candle.high) - 1.0 if candle.high > 0 else -1.0
            favorable = (entry_price / candle.low) - 1.0 if candle.low > 0 else -1.0
        best_return = max(best_return, favorable)
        if adverse <= -stop_loss_pct:
            return 0, adverse, "stop_first"
        if favorable >= target_return:
            return 1, favorable, "target_first"

    if last_close <= 0:
        return 0, best_return, "invalid_close"
    final_return = math.log(last_close / entry_price) * direction
    return (
        1 if final_return >= fallback_threshold else 0,
        final_return,
        "fallback_close",
    )


if __name__ == "__main__":
    main()
