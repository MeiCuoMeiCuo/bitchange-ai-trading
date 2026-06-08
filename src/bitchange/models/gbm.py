from __future__ import annotations

import json
import math
import pickle
import warnings
from pathlib import Path
from typing import Any

from bitchange.core.types import (
    FeatureSnapshot,
    ModelPrediction,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.models.meta import META_FEATURE_NAMES, build_meta_features
from bitchange.models.simple import SimplePredictionModel


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names.*",
    category=UserWarning,
)


class GBMPredictionModel:
    """LightGBM direction model with the same public interface as SimplePredictionModel."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"GBM model not found: {self.model_path}")

        with self.model_path.open("rb") as handle:
            payload = pickle.load(handle)

        if isinstance(payload, dict):
            self.model = payload["model"]
            self.feature_names = list(payload.get("feature_names", []))
            self.calibrators = dict(payload.get("calibrators", {}))
            self.inverse_label_map = {
                int(key): int(value)
                for key, value in dict(payload.get("inverse_label_map", {})).items()
            }
        else:
            self.model = payload
            self.feature_names = []
            self.calibrators = {}
            self.inverse_label_map = {0: -1, 1: 0, 2: 1}

        self.meta_path = self.model_path.with_suffix(".meta.json")
        self.meta = {}
        if self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if not self.feature_names:
                self.feature_names = list(self.meta.get("feature_names", []))

        if not self.feature_names:
            raise ValueError(f"GBM feature names missing for model: {self.model_path}")

        self.horizon_seconds = int(
            float(self.meta.get("horizon_minutes", 30.0) or 30.0) * 60
        )
        self._simple_model = SimplePredictionModel(horizon_seconds=self.horizon_seconds)

    def predict(
        self,
        features: FeatureSnapshot,
        coin_type: str | None = None,
    ) -> ModelPrediction:
        values = self._feature_values(features)
        probabilities_raw = self.model.predict_proba([values])
        probabilities = list(probabilities_raw[0])
        class_labels = list(getattr(self.model, "classes_", range(len(probabilities))))
        encoded_probs = {
            int(class_label): float(probability)
            for class_label, probability in zip(class_labels, probabilities)
        }
        label_probs = {
            self.inverse_label_map.get(encoded_label, encoded_label): probability
            for encoded_label, probability in encoded_probs.items()
        }

        p_down = float(label_probs.get(-1, 0.0))
        p_flat = float(label_probs.get(0, 0.0))
        p_up = float(label_probs.get(1, 0.0))
        total = p_down + p_flat + p_up
        if total > 0:
            p_down /= total
            p_flat /= total
            p_up /= total

        raw_p_down = p_down
        raw_p_up = p_up
        p_down = self._calibrated_probability("down", p_down)
        p_up = self._calibrated_probability("up", p_up)
        directional_total = p_down + p_up
        if directional_total > 1.0:
            p_down /= directional_total
            p_up /= directional_total
            p_flat = 0.0
        else:
            p_flat = 1.0 - directional_total

        expected_return = (p_up - p_down) * max(features.ewma_volatility, 0.0) * 5.0
        confidence = max(p_up, p_down)
        trend_return = (
            features.return_10
            if abs(features.return_10) >= abs(features.return_3)
            else features.return_3
        )

        return ModelPrediction(
            symbol=features.symbol,
            timestamp=features.timestamp,
            horizon_seconds=self.horizon_seconds,
            direction_prob={
                "up": p_up,
                "down": p_down,
                "flat": p_flat,
            },
            expected_return=expected_return,
            predicted_volatility=features.ewma_volatility,
            market_regime=features.market_regime,
            slippage_risk=self._slippage_risk(features),
            confidence=confidence,
            reasons=[
                f"model=gbm",
                f"model_path={self.model_path}",
                f"p_up={p_up:.4f}",
                f"p_down={p_down:.4f}",
                f"p_flat={p_flat:.4f}",
                f"raw_p_up={raw_p_up:.4f}",
                f"raw_p_down={raw_p_down:.4f}",
                f"coin_type={coin_type or 'default'}",
            ],
            trend_return=trend_return,
            trend_strength=features.trend_strength,
            model_name="gbm",
        )

    def _feature_values(self, features: FeatureSnapshot) -> list[float]:
        values = self._feature_value_map(features)
        return [float(values.get(name, 0.0)) for name in self.feature_names]

    def _feature_value_map(self, features: FeatureSnapshot) -> dict[str, float]:
        raw = dict(features.raw or {})
        close_price = _float(raw.get("close_price"), features.mid_price)
        open_price = _float(raw.get("open_price"), close_price)
        high_price = _float(raw.get("high_price"), close_price)
        low_price = _float(raw.get("low_price"), close_price)
        quote_volume = max(0.0, _float(raw.get("quote_volume"), 0.0))
        denominator = close_price if close_price > 0 else 1.0
        upper_wick = max(high_price - max(open_price, close_price), 0.0)
        lower_wick = max(min(open_price, close_price) - low_price, 0.0)

        values = {
            "return_1": features.return_1,
            "return_3": features.return_3,
            "return_10": features.return_10,
            "ewma_volatility": features.ewma_volatility,
            "trend_strength": features.trend_strength,
            "trend_quality": features.trend_quality,
            "whipsaw_score": features.whipsaw_score,
            "range_position": features.range_position,
            "order_book_imbalance": features.order_book_imbalance,
            "cross_exchange_spread": features.cross_exchange_spread,
            "max_spread_pct": features.max_spread_pct,
            "log_quote_volume": math.log1p(quote_volume),
            "bar_range_pct": max(high_price - low_price, 0.0) / denominator,
            "bar_body_pct": abs(close_price - open_price) / denominator,
            "upper_wick_pct": upper_wick / denominator,
            "lower_wick_pct": lower_wick / denominator,
        }
        for name in self.feature_names:
            if name.startswith("symbol_"):
                values[name] = 1.0 if features.symbol == name.removeprefix("symbol_") else 0.0

        simple_prediction = self._simple_model.predict(features)
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol=features.symbol,
            confidence=0.0,
            entry_type=OrderType.LIMIT,
            leverage=0,
            risk_fraction=0.0,
            stop_loss_pct=0.0,
            take_profit_pct=0.0,
            max_hold_seconds=0,
            reason="gbm_feature_reconstruction",
        )
        meta_values = build_meta_features(features, simple_prediction, intent, None)
        for name, value in zip(META_FEATURE_NAMES, meta_values):
            values[f"meta_{name}"] = float(value)
        return values

    def _slippage_risk(self, features: FeatureSnapshot) -> str:
        if features.max_spread_pct > 0.002:
            return "high"
        if features.max_spread_pct > 0.001:
            return "medium"
        return "low"

    def _calibrated_probability(self, name: str, probability: float) -> float:
        calibrator = self.calibrators.get(name)
        if calibrator is None:
            return _clamp(probability, 0.0, 1.0)
        calibrated = float(calibrator.predict([probability])[0])
        return _clamp(calibrated, 0.0, 1.0)


def build_prediction_model(
    model_name: str = "simple",
    model_path: str | Path | None = None,
):
    normalized = model_name.lower().strip()
    if normalized == "simple":
        return SimplePredictionModel()
    if normalized == "gbm":
        return GBMPredictionModel(resolve_gbm_model_path(model_path))
    raise ValueError(f"Unsupported prediction model: {model_name}")


def resolve_gbm_model_path(model_path: str | Path | None = None) -> Path:
    if model_path:
        return Path(model_path)
    candidates = sorted(Path("models").glob("direction_gbm_*.pkl"))
    if not candidates:
        raise FileNotFoundError(
            "No GBM model found. Expected models/direction_gbm_<YYYYMMDD>.pkl"
        )
    return candidates[-1]


def _float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return number


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
