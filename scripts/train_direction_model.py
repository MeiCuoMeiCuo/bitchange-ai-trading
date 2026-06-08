#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import pickle
import time
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.metrics import roc_auc_score

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.core.types import (
    MarketSnapshot,
    ModelPrediction,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.models.meta import META_FEATURE_NAMES, build_meta_features
from bitchange.models.simple import FeatureBuilder, SimplePredictionModel


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names.*",
    category=UserWarning,
)

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
LABEL_MAP = {-1: 0, 0: 1, 1: 2}
INVERSE_LABEL_MAP = {0: -1, 1: 0, 2: 1}
CORE_FEATURE_NAMES = [
    "return_1",
    "return_3",
    "return_10",
    "ewma_volatility",
    "trend_strength",
    "trend_quality",
    "whipsaw_score",
    "range_position",
    "order_book_imbalance",
    "cross_exchange_spread",
    "max_spread_pct",
    "log_quote_volume",
    "bar_range_pct",
    "bar_body_pct",
    "upper_wick_pct",
    "lower_wick_pct",
    "symbol_BTCUSDT",
    "symbol_ETHUSDT",
    "symbol_SOLUSDT",
]
FEATURE_NAMES = CORE_FEATURE_NAMES + [f"meta_{name}" for name in META_FEATURE_NAMES]


@dataclass(frozen=True)
class Candle:
    symbol: str
    open_time_ms: int
    close_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float

    @property
    def timestamp(self) -> float:
        return self.close_time_ms / 1000


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a LightGBM 30-minute direction model from 5m futures bars."
    )
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--interval", default="5m")
    parser.add_argument("--horizon-bars", type=int, default=6)
    parser.add_argument("--label-threshold", type=float, default=0.006)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--embargo-bars", type=int, default=24)
    parser.add_argument("--warmup-bars", type=int, default=60)
    parser.add_argument("--cache-dir", default="runs/cache/direction_gbm")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--log", default="")
    parser.add_argument("--end-ms", type=int, default=0)
    args = parser.parse_args()

    try:
        from lightgbm import LGBMClassifier
    except Exception as exc:  # noqa: BLE001 - show the real platform dependency error
        raise SystemExit(
            "LightGBM is required. Run `uv run --extra models ...`; on macOS "
            "`brew install libomp` may also be needed. Import error: "
            f"{exc}"
        ) from exc

    symbols = [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
    end_ms = args.end_ms or int(time.time() * 1000)
    start_ms = end_ms - args.days * 24 * 60 * 60 * 1000
    cache_dir = Path(args.cache_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log or f"runs/train_direction_model_{_stamp()}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    _log(log_path, "Step 4/6 / GBM training start")
    _log(
        log_path,
        (
            f"symbols={','.join(symbols)} interval={args.interval} "
            f"days={args.days} horizon_bars={args.horizon_bars}"
        ),
    )

    candles_by_symbol, data_source = _fetch_candles(
        symbols=symbols,
        interval=args.interval,
        start_ms=start_ms,
        end_ms=end_ms,
        cache_dir=cache_dir,
        log_path=log_path,
    )
    rows = _build_rows(
        candles_by_symbol=candles_by_symbol,
        symbols=symbols,
        horizon_bars=args.horizon_bars,
        label_threshold=args.label_threshold,
        warmup_bars=args.warmup_bars,
    )
    if len(rows) < 1_000:
        raise SystemExit(f"Not enough training rows: {len(rows)}")

    rows.sort(key=lambda row: (row["timestamp_ms"], row["symbol"]))
    X = np.array([row["features"] for row in rows], dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=1_000.0, neginf=-1_000.0)
    X = np.clip(X, -1_000.0, 1_000.0)
    y_raw = np.array([row["label"] for row in rows], dtype=int)
    y = np.array([LABEL_MAP[int(label)] for label in y_raw], dtype=int)
    timestamps_ms = np.array([int(row["timestamp_ms"]) for row in rows], dtype=np.int64)

    class_counts = {
        str(label): int((y_raw == label).sum())
        for label in [-1, 0, 1]
    }
    _log(log_path, f"rows={len(rows)} class_counts={json.dumps(class_counts)}")

    model_params = {
        "objective": "multiclass",
        "num_class": 3,
        "n_estimators": 450,
        "learning_rate": 0.035,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 80,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.05,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }
    fold_metrics = []
    fold_lines = []
    folds = _purged_time_folds(
        timestamps_ms,
        folds=args.folds,
        purge_bars=args.horizon_bars,
        embargo_bars=args.embargo_bars,
        interval_ms=_interval_ms(args.interval),
    )
    calibration_payload = None
    for fold in folds:
        model = LGBMClassifier(**model_params)
        model.fit(X[fold["train_indices"]], y[fold["train_indices"]])
        probabilities = model.predict_proba(X[fold["valid_indices"]])
        if fold["fold"] == folds[-1]["fold"]:
            calibration_payload = _fit_isotonic_calibrators(
                y_valid=y[fold["valid_indices"]],
                probabilities=probabilities,
                classes=list(getattr(model, "classes_", [0, 1, 2])),
                fold_number=fold["fold"],
            )
        metrics = _fold_auc_metrics(
            fold_number=fold["fold"],
            y_valid=y[fold["valid_indices"]],
            probabilities=probabilities,
            train_rows=len(fold["train_indices"]),
            valid_rows=len(fold["valid_indices"]),
            valid_start_ms=fold["valid_start_ms"],
            valid_end_ms=fold["valid_end_ms"],
        )
        fold_metrics.append(metrics)
        line = _format_fold_auc(metrics)
        fold_lines.append(line)
        print(line, flush=True)
        _log(log_path, line)

    final_model = LGBMClassifier(**model_params)
    final_model.fit(X, y)

    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    model_path = model_dir / f"direction_gbm_{today}.pkl"
    meta_path = model_dir / f"direction_gbm_{today}.meta.json"
    reliability_path = model_dir / f"direction_gbm_{today}.reliability.png"
    calibrators = {}
    calibration_metrics = {}
    if calibration_payload is not None:
        calibrators = calibration_payload["calibrators"]
        calibration_metrics = calibration_payload["metrics"]
        calibration_metrics["reliability_diagram"] = str(reliability_path)
        _save_reliability_diagram(
            calibration_payload["reliability"],
            reliability_path,
        )
        _log(
            log_path,
            "Step 6 / Isotonic calibration "
            f"fold={calibration_metrics['fold']} "
            f"brier_up_before={calibration_metrics['up']['brier_before']:.6f} "
            f"brier_up_after={calibration_metrics['up']['brier_after']:.6f} "
            f"brier_down_before={calibration_metrics['down']['brier_before']:.6f} "
            f"brier_down_after={calibration_metrics['down']['brier_after']:.6f} "
            f"reliability={reliability_path}",
        )
    mean_auc_by_class = _mean_auc_by_class(fold_metrics)
    best_class_auc = max(
        [value for value in mean_auc_by_class.values() if value is not None],
        default=0.0,
    )
    meta = {
        "model_type": "lightgbm_multiclass_direction",
        "feature_names": FEATURE_NAMES,
        "feature_count": len(FEATURE_NAMES),
        "symbols": symbols,
        "interval": args.interval,
        "training_start": _iso(start_ms),
        "training_end": _iso(end_ms),
        "days": args.days,
        "horizon_bars": args.horizon_bars,
        "horizon_minutes": args.horizon_bars * _interval_ms(args.interval) / 60_000,
        "label_threshold": args.label_threshold,
        "label_definition": {
            "1": f"future_{args.horizon_bars}_bar_return > {args.label_threshold}",
            "-1": f"future_{args.horizon_bars}_bar_return < {-args.label_threshold}",
            "0": "otherwise",
        },
        "label_map": {str(key): value for key, value in LABEL_MAP.items()},
        "class_counts": class_counts,
        "samples": len(rows),
        "folds": fold_metrics,
        "mean_auc_by_class": mean_auc_by_class,
        "best_class_auc": best_class_auc,
        "model_params": model_params,
        "data_source": data_source,
        "calibration": calibration_metrics,
        "artifacts": {
            "model": str(model_path),
            "meta": str(meta_path),
            "log": str(log_path),
            "reliability_diagram": str(reliability_path),
        },
        "notes": [
            "Meta features are built with canonical long direction=1.",
            "Intent-dependent risk fields are defaulted to zero for this direction model.",
            "This script only trains artifacts and does not modify runtime trading paths.",
        ],
    }
    with model_path.open("wb") as handle:
        pickle.dump(
            {
                "model": final_model,
                "feature_names": FEATURE_NAMES,
                "label_map": LABEL_MAP,
                "inverse_label_map": INVERSE_LABEL_MAP,
                "calibrators": calibrators,
                "calibration": calibration_metrics,
                "metadata": meta,
            },
            handle,
        )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nCV AUC table", flush=True)
    for line in fold_lines:
        print(line, flush=True)
    print(
        f"saved_model={model_path} saved_meta={meta_path} "
        f"reliability={reliability_path} best_class_cv_auc={best_class_auc:.4f}",
        flush=True,
    )
    if calibration_metrics:
        print(
            "calibration_brier "
            f"up={calibration_metrics['up']['brier_before']:.6f}->"
            f"{calibration_metrics['up']['brier_after']:.6f} "
            f"down={calibration_metrics['down']['brier_before']:.6f}->"
            f"{calibration_metrics['down']['brier_after']:.6f}",
            flush=True,
        )
    _log(
        log_path,
        f"Step 4 / GBM 训练完成 / AUC={best_class_auc:.4f} "
        f"model={model_path} meta={meta_path}",
    )
    if calibration_metrics:
        _log(
            log_path,
            "Step 6 / GBM 校准完成 / "
            f"Brier up={calibration_metrics['up']['brier_before']:.6f}->"
            f"{calibration_metrics['up']['brier_after']:.6f}; "
            f"down={calibration_metrics['down']['brier_before']:.6f}->"
            f"{calibration_metrics['down']['brier_after']:.6f}",
        )


def _fetch_candles(
    symbols: list[str],
    interval: str,
    start_ms: int,
    end_ms: int,
    cache_dir: Path,
    log_path: Path,
) -> tuple[dict[str, list[Candle]], str]:
    try:
        candles = {
            symbol: _fetch_symbol_with_connector(symbol, interval, start_ms, end_ms, cache_dir)
            for symbol in symbols
        }
        _validate_candles(candles)
        return candles, "binance_connector"
    except Exception as exc:  # noqa: BLE001 - fallback path should preserve the reason
        _log(log_path, f"connector_fetch_failed={exc}; fallback=ccxt")
        candles = {
            symbol: _fetch_symbol_with_ccxt(symbol, interval, start_ms, end_ms, cache_dir)
            for symbol in symbols
        }
        _validate_candles(candles)
        return candles, "ccxt_binanceusdm"


def _fetch_symbol_with_connector(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    cache_dir: Path,
) -> list[Candle]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"binance_{symbol}_{interval}_{start_ms}_{end_ms}.json"
    if cache_file.exists():
        rows = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        client = BinanceFuturesPublicClient()
        rows = []
        cursor = start_ms
        step_ms = _interval_ms(interval)
        while cursor < end_ms:
            chunk = client.get_klines(
                symbol=symbol,
                interval=interval,
                start_time_ms=cursor,
                end_time_ms=end_ms,
                limit=1500,
            )
            if not chunk:
                break
            rows.extend(chunk)
            last_open = int(chunk[-1][0])
            cursor = last_open + step_ms
            if len(chunk) < 1500:
                break
        cache_file.write_text(json.dumps(rows), encoding="utf-8")
    return [
        _parse_binance_candle(symbol, row)
        for row in rows
        if start_ms <= int(row[0]) < end_ms
    ]


def _fetch_symbol_with_ccxt(
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    cache_dir: Path,
) -> list[Candle]:
    try:
        import ccxt
    except ImportError as exc:
        raise RuntimeError(
            "ccxt fallback requires `uv run --extra exchange ...` or `pip install ccxt`"
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"ccxt_binanceusdm_{symbol}_{interval}_{start_ms}_{end_ms}.json"
    if cache_file.exists():
        rows = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        exchange = ccxt.binanceusdm({"enableRateLimit": True})
        rows = []
        cursor = start_ms
        step_ms = _interval_ms(interval)
        market_symbol = _ccxt_symbol(symbol)
        while cursor < end_ms:
            chunk = exchange.fetch_ohlcv(market_symbol, timeframe=interval, since=cursor, limit=1500)
            chunk = [row for row in chunk if row[0] < end_ms]
            if not chunk:
                break
            rows.extend(chunk)
            cursor = int(chunk[-1][0]) + step_ms
            if len(chunk) < 1500:
                break
        cache_file.write_text(json.dumps(rows), encoding="utf-8")
    return [
        _parse_ccxt_candle(symbol, row, _interval_ms(interval))
        for row in rows
        if start_ms <= int(row[0]) < end_ms
    ]


def _build_rows(
    candles_by_symbol: dict[str, list[Candle]],
    symbols: list[str],
    horizon_bars: int,
    label_threshold: float,
    warmup_bars: int,
) -> list[dict]:
    feature_builder = FeatureBuilder(base_exchange="BINANCE")
    prediction_model = SimplePredictionModel(horizon_seconds=horizon_bars * 5 * 60)
    rows = []
    for symbol in symbols:
        candles = sorted(candles_by_symbol.get(symbol, []), key=lambda candle: candle.open_time_ms)
        closes = [candle.close for candle in candles]
        for index, candle in enumerate(candles):
            future_index = index + horizon_bars
            if future_index >= len(candles):
                break
            snapshot = MarketSnapshot(
                exchange="BINANCE",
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
            if int(features.raw.get("history_bars", 0) or 0) < warmup_bars:
                continue
            prediction = prediction_model.predict(features)
            future_return = closes[future_index] / candle.close - 1.0 if candle.close > 0 else 0.0
            if future_return > label_threshold:
                label = 1
            elif future_return < -label_threshold:
                label = -1
            else:
                label = 0
            rows.append(
                {
                    "symbol": symbol,
                    "timestamp_ms": candle.close_time_ms,
                    "features": _feature_row(symbol, symbols, candle, features, prediction),
                    "label": label,
                    "future_return": future_return,
                }
            )
    return rows


def _feature_row(
    symbol: str,
    symbols: list[str],
    candle: Candle,
    features,
    prediction: ModelPrediction,
) -> list[float]:
    quote_volume = max(candle.quote_volume, 0.0)
    candle_range = max(candle.high - candle.low, 0.0)
    denominator = candle.close if candle.close > 0 else 1.0
    upper_wick = max(candle.high - max(candle.open, candle.close), 0.0)
    lower_wick = max(min(candle.open, candle.close) - candle.low, 0.0)
    intent = TradeIntent(
        action=TradeAction.OPEN_LONG,
        symbol=symbol,
        confidence=0.0,
        entry_type=OrderType.LIMIT,
        leverage=0,
        risk_fraction=0.0,
        stop_loss_pct=0.0,
        take_profit_pct=0.0,
        max_hold_seconds=0,
        reason="direction_training_default",
    )
    meta_values = build_meta_features(features, prediction, intent, derivatives=None)
    core_values = [
        features.return_1,
        features.return_3,
        features.return_10,
        features.ewma_volatility,
        features.trend_strength,
        features.trend_quality,
        features.whipsaw_score,
        features.range_position,
        features.order_book_imbalance,
        features.cross_exchange_spread,
        features.max_spread_pct,
        math.log1p(quote_volume),
        candle_range / denominator,
        abs(candle.close - candle.open) / denominator,
        upper_wick / denominator,
        lower_wick / denominator,
    ]
    core_values.extend(1.0 if symbol == candidate else 0.0 for candidate in SYMBOLS)
    return [float(value) for value in core_values + meta_values]


def _purged_time_folds(
    timestamps_ms: np.ndarray,
    folds: int,
    purge_bars: int,
    embargo_bars: int,
    interval_ms: int,
) -> list[dict]:
    unique_times = np.array(sorted(set(int(value) for value in timestamps_ms)), dtype=np.int64)
    fold_time_blocks = np.array_split(unique_times, folds)
    result = []
    purge_ms = purge_bars * interval_ms
    embargo_ms = embargo_bars * interval_ms
    all_indices = np.arange(len(timestamps_ms))
    for fold_number, valid_times in enumerate(fold_time_blocks, start=1):
        if len(valid_times) == 0:
            continue
        valid_start = int(valid_times[0])
        valid_end = int(valid_times[-1])
        valid_mask = (timestamps_ms >= valid_start) & (timestamps_ms <= valid_end)
        train_mask = (timestamps_ms < valid_start - purge_ms) | (
            timestamps_ms > valid_end + embargo_ms
        )
        train_indices = all_indices[train_mask]
        valid_indices = all_indices[valid_mask]
        if len(train_indices) == 0 or len(valid_indices) == 0:
            continue
        result.append(
            {
                "fold": fold_number,
                "train_indices": train_indices,
                "valid_indices": valid_indices,
                "valid_start_ms": valid_start,
                "valid_end_ms": valid_end,
            }
        )
    return result


def _fold_auc_metrics(
    fold_number: int,
    y_valid: np.ndarray,
    probabilities: np.ndarray,
    train_rows: int,
    valid_rows: int,
    valid_start_ms: int,
    valid_end_ms: int,
) -> dict:
    by_class = {}
    for class_index, label in INVERSE_LABEL_MAP.items():
        binary = (y_valid == class_index).astype(int)
        by_class[str(label)] = (
            float(roc_auc_score(binary, probabilities[:, class_index]))
            if len(set(binary.tolist())) == 2
            else None
        )
    try:
        macro_ovr_auc = float(
            roc_auc_score(
                y_valid,
                probabilities,
                labels=[0, 1, 2],
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        macro_ovr_auc = None
    return {
        "fold": fold_number,
        "train_rows": train_rows,
        "valid_rows": valid_rows,
        "valid_start": _iso(valid_start_ms),
        "valid_end": _iso(valid_end_ms),
        "auc_by_class": by_class,
        "macro_ovr_auc": macro_ovr_auc,
    }


def _fit_isotonic_calibrators(
    y_valid: np.ndarray,
    probabilities: np.ndarray,
    classes: list[int],
    fold_number: int,
) -> dict:
    result = {
        "fold": fold_number,
        "calibrators": {},
        "metrics": {"fold": fold_number},
        "reliability": {},
    }
    for label_name, encoded_label in {"down": LABEL_MAP[-1], "up": LABEL_MAP[1]}.items():
        column = _probability_column(classes, encoded_label)
        raw_prob = probabilities[:, column]
        target = (y_valid == encoded_label).astype(int)
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.fit(raw_prob, target)
        calibrated_prob = np.clip(calibrator.predict(raw_prob), 0.0, 1.0)
        result["calibrators"][label_name] = calibrator
        result["metrics"][label_name] = {
            "positive_rate": float(target.mean()),
            "brier_before": float(brier_score_loss(target, raw_prob)),
            "brier_after": float(brier_score_loss(target, calibrated_prob)),
            "samples": int(len(target)),
            "reliability_before": _reliability_bins(raw_prob, target),
            "reliability_after": _reliability_bins(calibrated_prob, target),
        }
        result["reliability"][label_name] = {
            "target": target,
            "before": raw_prob,
            "after": calibrated_prob,
        }
    return result


def _probability_column(classes: list[int], encoded_label: int) -> int:
    try:
        return classes.index(encoded_label)
    except ValueError as exc:
        raise ValueError(f"Class {encoded_label} missing from LightGBM probabilities") from exc


def _reliability_bins(probabilities: np.ndarray, target: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        left = edges[index]
        right = edges[index + 1]
        if index == bins - 1:
            mask = (probabilities >= left) & (probabilities <= right)
        else:
            mask = (probabilities >= left) & (probabilities < right)
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin_left": float(left),
                "bin_right": float(right),
                "mean_predicted": float(probabilities[mask].mean()),
                "observed_rate": float(target[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return rows


def _save_reliability_diagram(reliability: dict, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, label_name in zip(axes, ["up", "down"]):
        payload = reliability[label_name]
        target = payload["target"]
        before = payload["before"]
        after = payload["after"]
        before_bins = _reliability_bins(before, target)
        after_bins = _reliability_bins(after, target)
        axis.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
        if before_bins:
            axis.plot(
                [row["mean_predicted"] for row in before_bins],
                [row["observed_rate"] for row in before_bins],
                marker="o",
                label="before",
            )
        if after_bins:
            axis.plot(
                [row["mean_predicted"] for row in after_bins],
                [row["observed_rate"] for row in after_bins],
                marker="o",
                label="after",
            )
        axis.set_title(f"{label_name} calibration")
        axis.set_xlabel("Predicted probability")
        axis.set_ylabel("Observed frequency")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(True, alpha=0.25)
        axis.legend()
    fig.suptitle("GBM Reliability Diagram - Isotonic Calibration")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _mean_auc_by_class(fold_metrics: list[dict]) -> dict[str, float | None]:
    result = {}
    for label in ["-1", "0", "1"]:
        values = [
            metric["auc_by_class"].get(label)
            for metric in fold_metrics
            if metric["auc_by_class"].get(label) is not None
        ]
        result[label] = float(sum(values) / len(values)) if values else None
    return result


def _format_fold_auc(metrics: dict) -> str:
    class_auc = metrics["auc_by_class"]
    return (
        f"fold={metrics['fold']} train={metrics['train_rows']} "
        f"valid={metrics['valid_rows']} "
        f"auc_down={_fmt_auc(class_auc.get('-1'))} "
        f"auc_flat={_fmt_auc(class_auc.get('0'))} "
        f"auc_up={_fmt_auc(class_auc.get('1'))} "
        f"macro_ovr={_fmt_auc(metrics.get('macro_ovr_auc'))}"
    )


def _fmt_auc(value: float | None) -> str:
    return "nan" if value is None else f"{value:.4f}"


def _validate_candles(candles_by_symbol: dict[str, list[Candle]]) -> None:
    missing = [symbol for symbol, candles in candles_by_symbol.items() if not candles]
    if missing:
        raise ValueError(f"No candles for: {','.join(missing)}")


def _parse_binance_candle(symbol: str, row: list) -> Candle:
    return Candle(
        symbol=symbol,
        open_time_ms=int(row[0]),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        volume=float(row[5]),
        close_time_ms=int(row[6]),
        quote_volume=float(row[7]),
    )


def _parse_ccxt_candle(symbol: str, row: list, interval_ms: int) -> Candle:
    close = float(row[4])
    volume = float(row[5])
    return Candle(
        symbol=symbol,
        open_time_ms=int(row[0]),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=close,
        volume=volume,
        close_time_ms=int(row[0]) + interval_ms - 1,
        quote_volume=volume * close,
    )


def _ccxt_symbol(symbol: str) -> str:
    if symbol.endswith("USDT"):
        base = symbol[:-4]
        return f"{base}/USDT:USDT"
    return symbol


def _interval_ms(interval: str) -> int:
    unit = interval[-1]
    value = int(interval[:-1])
    if unit == "m":
        return value * 60 * 1000
    if unit == "h":
        return value * 60 * 60 * 1000
    if unit == "d":
        return value * 24 * 60 * 60 * 1000
    raise ValueError(f"Unsupported interval: {interval}")


def _iso(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc).isoformat()


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _log(path: Path, message: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat()} {message}"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


if __name__ == "__main__":
    main()
