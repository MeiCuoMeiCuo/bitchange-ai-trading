#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    ModelPrediction,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.models.meta import META_FEATURE_NAMES, build_meta_features
from train_meta_model import (
    _auc,
    _choose_threshold,
    _fit_logistic,
    _predict,
    _threshold_metrics,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a meta-label model from executed backtest trades."
    )
    parser.add_argument("--summary", required=True)
    parser.add_argument("--train-folds", default="1-13")
    parser.add_argument("--holdout-folds", default="14-26")
    parser.add_argument("--output", default="models/meta_model_from_backtest.json")
    parser.add_argument("--min-train-rows", type=int, default=80)
    parser.add_argument("--model-kind", choices=["linear", "gbm"], default="gbm")
    parser.add_argument(
        "--label-mode",
        choices=["profitable", "take_profit"],
        default="take_profit",
    )
    args = parser.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    train_folds = _parse_fold_set(args.train_folds)
    holdout_folds = _parse_fold_set(args.holdout_folds)
    train_rows = _load_rows(summary, train_folds, args.label_mode)
    holdout_rows = _load_rows(summary, holdout_folds, args.label_mode)
    if len(train_rows) < args.min_train_rows:
        raise SystemExit(f"Not enough train rows: {len(train_rows)}")
    if not holdout_rows:
        raise SystemExit("No holdout rows found.")

    train_rows.sort(key=lambda row: row["timestamp"])
    split = max(1, int(len(train_rows) * 0.75))
    split = min(split, len(train_rows) - 1)
    fit_rows = train_rows[:split]
    tune_rows = train_rows[split:]

    X_fit, y_fit = _matrix(fit_rows)
    X_tune, y_tune = _matrix(tune_rows)
    X_holdout, y_holdout = _matrix(holdout_rows)

    mean = np.nan_to_num(X_fit.mean(axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.nan_to_num(X_fit.std(axis=0), nan=1.0, posinf=1.0, neginf=1.0)
    scale[scale < 1e-9] = 1.0
    X_fit_n = _normalize(X_fit, mean, scale)
    X_tune_n = _normalize(X_tune, mean, scale)
    X_holdout_n = _normalize(X_holdout, mean, scale)

    if args.model_kind == "gbm":
        model = _fit_gbm(X_fit_n, y_fit)
        fit_prob = _predict_gbm(model, X_fit_n)
        tune_prob = _predict_gbm(model, X_tune_n)
        holdout_prob = _predict_gbm(model, X_holdout_n)
        weights = None
        bias = None
    else:
        weights, bias = _fit_logistic(X_fit_n, y_fit)
        fit_prob = _predict(X_fit_n, weights, bias)
        tune_prob = _predict(X_tune_n, weights, bias)
        holdout_prob = _predict(X_holdout_n, weights, bias)
        model = None
    threshold, tune_threshold_metrics = _choose_threshold(tune_prob, y_tune)
    holdout_threshold_metrics = _threshold_metrics(holdout_prob, y_holdout, threshold)
    tune_trade_metrics = _threshold_trade_metrics(tune_prob, tune_rows, threshold)
    holdout_trade_metrics = _threshold_trade_metrics(holdout_prob, holdout_rows, threshold)

    metrics = {
        "source_summary": args.summary,
        "model_kind": args.model_kind,
        "label_mode": args.label_mode,
        "train_folds": sorted(train_folds),
        "holdout_folds": sorted(holdout_folds),
        "rows": len(train_rows) + len(holdout_rows),
        "train_rows": len(train_rows),
        "fit_rows": len(fit_rows),
        "tune_rows": len(tune_rows),
        "holdout_rows": len(holdout_rows),
        "train_positive_rate": float(np.mean([row["label"] for row in train_rows])),
        "holdout_positive_rate": float(y_holdout.mean()),
        "fit_auc": _auc(fit_prob, y_fit),
        "tune_auc": _auc(tune_prob, y_tune),
        "holdout_auc": _auc(holdout_prob, y_holdout),
        "threshold_metrics": tune_threshold_metrics,
        "holdout_threshold_metrics": holdout_threshold_metrics,
        "threshold_trade_metrics": tune_trade_metrics,
        "holdout_trade_metrics": holdout_trade_metrics,
    }
    metrics["promotion_gate"] = _promotion_gate(metrics)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.model_kind == "gbm":
        if output.suffix != ".pkl":
            output = output.with_suffix(".pkl")
        import pickle

        payload = {
            "model_type": "lightgbm_meta_label",
            "feature_names": META_FEATURE_NAMES,
            "model": model,
            "mean": mean.tolist(),
            "scale": scale.tolist(),
            "threshold": float(threshold),
            "metrics": metrics,
        }
        with output.open("wb") as handle:
            pickle.dump(payload, handle)
        meta_output = output.with_suffix(".meta.json")
        meta_output.write_text(
            json.dumps(
                {
                    "model_type": payload["model_type"],
                    "feature_names": META_FEATURE_NAMES,
                    "mean": mean.tolist(),
                    "scale": scale.tolist(),
                    "threshold": float(threshold),
                    "metrics": metrics,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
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
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"saved={output} train_rows={len(train_rows)} holdout_rows={len(holdout_rows)} "
        f"tune_auc={metrics['tune_auc']:.3f} holdout_auc={metrics['holdout_auc']:.3f} "
        f"threshold={threshold:.3f} holdout_precision={holdout_threshold_metrics['precision']:.3f} "
        f"holdout_coverage={holdout_threshold_metrics['coverage']:.3f} "
        f"holdout_selected_net={holdout_trade_metrics['selected_net']:.2f} "
        f"holdout_selected_pf={holdout_trade_metrics['selected_profit_factor']:.3f} "
        f"promotable={metrics['promotion_gate']['promotable']}"
    )


def _fit_gbm(X: np.ndarray, y: np.ndarray):
    try:
        from lightgbm import LGBMClassifier
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "LightGBM is required for --model-kind gbm. "
            "Run `uv run --extra models ...`. Import error: "
            f"{exc}"
        ) from exc
    model = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.035,
        num_leaves=21,
        min_child_samples=50,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X, y.astype(int))
    return model


def _predict_gbm(model, X: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(X)
    classes = list(getattr(model, "classes_", [0, 1]))
    for index, class_label in enumerate(classes):
        if int(class_label) == 1:
            return probabilities[:, index]
    return probabilities[:, -1]


def _load_rows(summary: dict, folds: set[int], label_mode: str) -> list[dict]:
    rows = []
    for fold in summary.get("folds", []):
        fold_number = int(fold.get("fold", 0) or 0)
        if fold_number not in folds:
            continue
        log_path = fold.get("log")
        if not log_path:
            continue
        rows.extend(_rows_from_log(Path(log_path), fold_number, label_mode))
    return rows


def _rows_from_log(path: Path, fold_number: int, label_mode: str) -> list[dict]:
    entries: dict[tuple[str, str, float], list[float]] = {}
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("event") != "trade_event":
            continue
        order = event.get("order")
        if order:
            values = _features_from_event(event)
            if values:
                key = (
                    str(event.get("account_id", "")),
                    str(event.get("symbol", "")),
                    float(event.get("timestamp", 0.0) or 0.0),
                )
                entries[key] = values
        closed = event.get("closed_trade")
        if closed:
            key = (
                str(event.get("account_id", "")),
                str(closed.get("symbol", event.get("symbol", ""))),
                float(closed.get("opened_at", 0.0) or 0.0),
            )
            values = entries.get(key)
            if not values:
                continue
            net = float(closed.get("pnl", 0.0) or 0.0) - float(
                closed.get("fee", 0.0) or 0.0
            )
            close_reason = str(closed.get("reason", ""))
            label = 1 if net > 0 else 0
            if label_mode == "take_profit":
                label = 1 if close_reason == "take_profit" else 0
            rows.append(
                {
                    "fold": fold_number,
                    "timestamp": float(closed.get("closed_at", 0.0) or 0.0),
                    "features": values,
                    "label": label,
                    "net": net,
                    "close_reason": close_reason,
                }
            )
    return rows


def _features_from_event(event: dict) -> list[float] | None:
    features = event.get("features") or {}
    prediction = event.get("prediction") or {}
    intent = event.get("intent") or {}
    action_text = str(intent.get("action", "HOLD"))
    if action_text not in {"OPEN_LONG", "OPEN_SHORT"}:
        return None
    feature_snapshot = FeatureSnapshot(
        symbol=str(event.get("symbol", "")),
        timestamp=float(event.get("timestamp", 0.0) or 0.0),
        base_exchange="BINANCE",
        mid_price=float(event.get("price", 0.0) or 0.0),
        return_1=float(features.get("return_1", 0.0) or 0.0),
        return_3=float(features.get("return_3", 0.0) or 0.0),
        return_10=float(features.get("return_10", 0.0) or 0.0),
        ewma_volatility=float(features.get("ewma_volatility", 0.0) or 0.0),
        order_book_imbalance=float(features.get("order_book_imbalance", 0.0) or 0.0),
        cross_exchange_spread=float(features.get("cross_exchange_spread", 0.0) or 0.0),
        max_spread_pct=float(features.get("max_spread_pct", 0.0) or 0.0),
        market_regime=str(features.get("market_regime", "")),
        trend_strength=float(features.get("trend_strength", 0.0) or 0.0),
        trend_quality=float(features.get("trend_quality", 1.0) or 1.0),
        whipsaw_score=float(features.get("whipsaw_score", 0.0) or 0.0),
        range_position=float(features.get("range_position", 0.5) or 0.5),
    )
    prediction_snapshot = ModelPrediction(
        symbol=feature_snapshot.symbol,
        timestamp=feature_snapshot.timestamp,
        horizon_seconds=300,
        direction_prob=dict(prediction.get("direction_prob", {})),
        expected_return=float(prediction.get("expected_return", 0.0) or 0.0),
        predicted_volatility=feature_snapshot.ewma_volatility,
        market_regime=feature_snapshot.market_regime,
        slippage_risk=str(prediction.get("slippage_risk", "low")),
        confidence=float(prediction.get("confidence", 0.0) or 0.0),
        trend_return=float(prediction.get("trend_return", 0.0) or 0.0),
        trend_strength=float(prediction.get("trend_strength", 0.0) or 0.0),
    )
    trade_intent = TradeIntent(
        action=TradeAction(action_text),
        symbol=feature_snapshot.symbol,
        confidence=float(intent.get("confidence", 0.0) or 0.0),
        entry_type=OrderType.LIMIT,
        leverage=int(intent.get("leverage", 1) or 1),
        risk_fraction=float(intent.get("risk_fraction", 0.0) or 0.0),
        stop_loss_pct=float(intent.get("stop_loss_pct", 0.0) or 0.0),
        take_profit_pct=float(intent.get("take_profit_pct", 0.0) or 0.0),
        max_hold_seconds=int(intent.get("max_hold_seconds", 0) or 0),
        reason=str(intent.get("reason", "")),
        opportunity_score=float(intent.get("opportunity_score", 0.0) or 0.0),
    )
    derivatives = _derivatives_from_event(event.get("derivatives"))
    return build_meta_features(
        feature_snapshot,
        prediction_snapshot,
        trade_intent,
        derivatives,
    )


def _derivatives_from_event(payload: dict | None) -> DerivativesSnapshot | None:
    if not payload:
        return None
    return DerivativesSnapshot(
        symbol=str(payload.get("symbol", "")),
        timestamp=float(payload.get("timestamp", 0.0) or 0.0),
        open_interest=_optional_float(payload.get("open_interest")),
        open_interest_change_pct=_optional_float(payload.get("open_interest_change_pct")),
        funding_rate=_optional_float(payload.get("funding_rate")),
        global_long_short_ratio=_optional_float(payload.get("global_long_short_ratio")),
        top_trader_account_ratio=_optional_float(payload.get("top_trader_account_ratio")),
        top_trader_position_ratio=_optional_float(payload.get("top_trader_position_ratio")),
        taker_buy_sell_ratio=_optional_float(payload.get("taker_buy_sell_ratio")),
        taker_buy_volume=_optional_float(payload.get("taker_buy_volume")),
        taker_sell_volume=_optional_float(payload.get("taker_sell_volume")),
        long_liquidation=_optional_float(payload.get("long_liquidation")),
        short_liquidation=_optional_float(payload.get("short_liquidation")),
        liquidation_imbalance=_optional_float(payload.get("liquidation_imbalance")),
        liquidation_stream=payload.get("liquidation_stream"),
    )


def _optional_float(value) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([row["features"] for row in rows], dtype=float)
    X = np.nan_to_num(X, nan=0.0, posinf=1_000.0, neginf=-1_000.0)
    X = np.clip(X, -1_000.0, 1_000.0)
    y = np.array([row["label"] for row in rows], dtype=float)
    return X, y


def _normalize(X: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.nan_to_num(
        np.clip((X - mean) / scale, -8.0, 8.0),
        nan=0.0,
        posinf=8.0,
        neginf=-8.0,
    )


def _threshold_trade_metrics(prob: np.ndarray, rows: list[dict], threshold: float) -> dict:
    selected_net: list[float] = []
    all_net: list[float] = []
    for probability, row in zip(prob, rows):
        net = float(row.get("net", 0.0) or 0.0)
        all_net.append(net)
        if float(probability) >= threshold:
            selected_net.append(net)

    return {
        "threshold": threshold,
        "selected": len(selected_net),
        "coverage": len(selected_net) / len(rows) if rows else 0.0,
        "selected_net": float(sum(selected_net)),
        "selected_avg_net": (
            float(sum(selected_net) / len(selected_net)) if selected_net else 0.0
        ),
        "selected_win_rate": (
            sum(1 for value in selected_net if value > 0) / len(selected_net)
            if selected_net
            else 0.0
        ),
        "selected_profit_factor": _profit_factor(selected_net),
        "base_net": float(sum(all_net)),
        "base_avg_net": float(sum(all_net) / len(all_net)) if all_net else 0.0,
        "base_profit_factor": _profit_factor(all_net),
    }


def _profit_factor(values: list[float]) -> float:
    gross_profit = sum(value for value in values if value > 0)
    gross_loss = -sum(value for value in values if value < 0)
    if gross_loss <= 1e-12:
        return 999.0 if gross_profit > 0 else 0.0
    return float(gross_profit / gross_loss)


def _parse_fold_set(value: str) -> set[int]:
    result: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            result.update(range(start, end + 1))
        else:
            result.add(int(part))
    return result


def _promotion_gate(metrics: dict) -> dict:
    holdout = metrics.get("holdout_threshold_metrics", {})
    holdout_trade = metrics.get("holdout_trade_metrics", {})
    reasons = []
    if float(metrics.get("holdout_auc", 0.0)) < 0.53:
        reasons.append("holdout_auc_below_0.53")
    if float(holdout.get("precision", 0.0)) < max(
        0.52,
        float(metrics.get("holdout_positive_rate", 0.0)) + 0.05,
    ):
        reasons.append("holdout_precision_not_better_than_base")
    if float(holdout.get("coverage", 0.0)) < 0.05:
        reasons.append("holdout_coverage_below_5pct")
    if float(holdout_trade.get("selected_net", 0.0)) <= 0:
        reasons.append("holdout_selected_net_not_positive")
    if float(holdout_trade.get("selected_profit_factor", 0.0)) < 1.05:
        reasons.append("holdout_selected_pf_below_1.05")
    return {
        "promotable": not reasons,
        "reasons": reasons,
    }


if __name__ == "__main__":
    main()
