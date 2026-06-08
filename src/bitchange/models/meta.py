from __future__ import annotations

import json
import math
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    ModelPrediction,
    TradeAction,
    TradeIntent,
)

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names.*",
    category=UserWarning,
)


META_FEATURE_NAMES = [
    "direction",
    "confidence",
    "expected_return_aligned",
    "prob_edge_aligned",
    "return_1_aligned",
    "return_3_aligned",
    "return_10_aligned",
    "ewma_volatility",
    "trend_strength",
    "trend_quality",
    "whipsaw_score",
    "range_position_directional",
    "order_book_imbalance_aligned",
    "cross_exchange_spread_aligned",
    "max_spread_pct",
    "stop_loss_pct",
    "take_profit_pct",
    "reward_risk",
    "opportunity_score",
    "open_interest_change_pct",
    "funding_rate_aligned",
    "global_lsr_crowding_aligned",
    "top_position_crowding_aligned",
    "taker_flow_aligned",
    "liquidation_imbalance_aligned",
    "liquidation_pressure",
    "symbol_family_major",
    "symbol_family_meme",
    "symbol_family_1000_contract",
    "intent_regime_trend",
    "intent_regime_mixed",
    "intent_regime_chop",
]

MAJOR_BASES = {"BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK"}
MEME_BASES = {
    "1000BONK",
    "1000FLOKI",
    "1000PEPE",
    "1000RATS",
    "1000SHIB",
    "BOME",
    "BONK",
    "DOGE",
    "FLOKI",
    "MEME",
    "NEIRO",
    "PEOPLE",
    "PEPE",
    "PENGU",
    "PUMP",
    "SHIB",
    "TRUMP",
    "USELESS",
    "WIF",
}


def build_meta_features(
    features: FeatureSnapshot,
    prediction: ModelPrediction,
    intent: TradeIntent,
    derivatives: DerivativesSnapshot | None = None,
) -> list[float]:
    direction = _direction(intent)
    directional_prob = (
        prediction.direction_prob.get("up", 0.0)
        if direction > 0
        else prediction.direction_prob.get("down", 0.0)
    )
    opposite_prob = (
        prediction.direction_prob.get("down", 0.0)
        if direction > 0
        else prediction.direction_prob.get("up", 0.0)
    )
    reward_risk = (
        intent.take_profit_pct / intent.stop_loss_pct
        if intent.stop_loss_pct > 0
        else 0.0
    )
    range_position_directional = (
        features.range_position if direction > 0 else 1.0 - features.range_position
    )
    family = _symbol_family(features.symbol)
    regime = _intent_regime(intent.reason)
    return [
        direction,
        intent.confidence,
        prediction.expected_return * direction,
        directional_prob - opposite_prob,
        features.return_1 * direction,
        features.return_3 * direction,
        features.return_10 * direction,
        features.ewma_volatility,
        features.trend_strength,
        features.trend_quality,
        features.whipsaw_score,
        range_position_directional,
        features.order_book_imbalance * direction,
        features.cross_exchange_spread * direction,
        features.max_spread_pct,
        intent.stop_loss_pct,
        intent.take_profit_pct,
        reward_risk,
        intent.opportunity_score,
        _none_to_zero(None if derivatives is None else derivatives.open_interest_change_pct),
        _none_to_zero(None if derivatives is None else derivatives.funding_rate) * direction,
        _ratio_log(None if derivatives is None else derivatives.global_long_short_ratio)
        * direction,
        _ratio_log(None if derivatives is None else derivatives.top_trader_position_ratio)
        * direction,
        _ratio_log(None if derivatives is None else derivatives.taker_buy_sell_ratio)
        * direction,
        _none_to_zero(None if derivatives is None else derivatives.liquidation_imbalance)
        * direction,
        _liquidation_pressure(derivatives),
        1.0 if family == "major" else 0.0,
        1.0 if family == "meme" else 0.0,
        1.0 if _base_symbol(features.symbol).startswith("1000") else 0.0,
        1.0 if regime == "trend" else 0.0,
        1.0 if regime == "mixed" else 0.0,
        1.0 if regime == "chop" else 0.0,
    ]


class MetaProbabilityModel(Protocol):
    feature_names: list[str]
    threshold: float
    metrics: dict

    def predict_proba(self, values: list[float]) -> float:
        ...


@dataclass(frozen=True)
class LinearMetaModel:
    feature_names: list[str]
    mean: list[float]
    scale: list[float]
    weights: list[float]
    bias: float
    threshold: float
    metrics: dict

    @classmethod
    def load(cls, path: str | Path) -> "LinearMetaModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            feature_names=list(payload["feature_names"]),
            mean=[float(value) for value in payload["mean"]],
            scale=[float(value) for value in payload["scale"]],
            weights=[float(value) for value in payload["weights"]],
            bias=float(payload["bias"]),
            threshold=float(payload.get("threshold", 0.50)),
            metrics=dict(payload.get("metrics", {})),
        )

    def predict_proba(self, values: list[float]) -> float:
        score = self.bias
        for value, mean, scale, weight in zip(
            values,
            self.mean,
            self.scale,
            self.weights,
        ):
            normalized = (value - mean) / (scale if scale > 1e-12 else 1.0)
            normalized = max(-8.0, min(8.0, normalized))
            score += normalized * weight
        return _sigmoid(score)


@dataclass(frozen=True)
class GBMMetaModel:
    feature_names: list[str]
    model: object
    mean: list[float]
    scale: list[float]
    threshold: float
    metrics: dict

    @classmethod
    def load(cls, path: str | Path) -> "GBMMetaModel":
        with Path(path).open("rb") as handle:
            payload = pickle.load(handle)
        feature_names = list(payload["feature_names"])
        return cls(
            feature_names=feature_names,
            model=payload["model"],
            mean=[float(value) for value in payload.get("mean", [0.0] * len(feature_names))],
            scale=[
                float(value) if float(value) > 1e-12 else 1.0
                for value in payload.get("scale", [1.0] * len(feature_names))
            ],
            threshold=float(payload.get("threshold", 0.50)),
            metrics=dict(payload.get("metrics", {})),
        )

    def predict_proba(self, values: list[float]) -> float:
        normalized = [
            max(-8.0, min(8.0, (value - mean) / scale))
            for value, mean, scale in zip(values, self.mean, self.scale)
        ]
        probabilities = self.model.predict_proba([normalized])
        classes = list(getattr(self.model, "classes_", [0, 1]))
        row = probabilities[0]
        for class_label, probability in zip(classes, row):
            if int(class_label) == 1:
                return float(probability)
        return float(row[-1])


class MetaModelTradeFilter:
    """Post-signal meta-label filter: the strategy proposes, the model vetoes."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self.model: MetaProbabilityModel | None = None
        if config.meta_model_enabled and config.meta_model_path:
            loaded = _load_meta_model(config.meta_model_path)
            promotion_gate = loaded.metrics.get("promotion_gate", {})
            if promotion_gate.get("promotable", True):
                self.model = loaded

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        prediction: ModelPrediction,
        derivatives: DerivativesSnapshot | None = None,
    ) -> TradeIntent:
        if self.model is None or intent.action == TradeAction.HOLD:
            return intent

        values = _align_values(
            build_meta_features(features, prediction, intent, derivatives),
            self.model.feature_names,
        )
        probability = self.model.predict_proba(values)
        threshold = self.config.meta_model_min_prob or self.model.threshold
        if probability < threshold:
            from dataclasses import replace

            return replace(
                intent,
                action=TradeAction.HOLD,
                reason=(
                    "Meta-label model blocked entry "
                    f"(prob={probability:.3f}, threshold={threshold:.3f})."
                ),
            )

        min_scale = self.config.meta_model_risk_scale_min
        if min_scale > 0 and probability < 0.75:
            from dataclasses import replace

            risk_scale = min(1.0, max(min_scale, probability / 0.75))
            return replace(
                intent,
                risk_fraction=intent.risk_fraction * risk_scale,
                reason=(
                    f"{intent.reason}; meta_model_prob={probability:.3f}; "
                    f"risk_scale={risk_scale:.2f}"
                ),
            )
        return intent


def _load_meta_model(path: str | Path) -> MetaProbabilityModel:
    model_path = Path(path)
    if model_path.suffix == ".pkl":
        return GBMMetaModel.load(model_path)
    return LinearMetaModel.load(model_path)


def _align_values(values: list[float], feature_names: list[str]) -> list[float]:
    current = dict(zip(META_FEATURE_NAMES, values))
    return [float(current.get(name, 0.0)) for name in feature_names]


def _direction(intent: TradeIntent) -> float:
    if intent.action == TradeAction.OPEN_LONG:
        return 1.0
    if intent.action == TradeAction.OPEN_SHORT:
        return -1.0
    return 0.0


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _none_to_zero(value: float | None) -> float:
    return 0.0 if value is None else float(value)


def _ratio_log(value: float | None) -> float:
    if value is None or value <= 0:
        return 0.0
    return math.log(value)


def _liquidation_pressure(derivatives: DerivativesSnapshot | None) -> float:
    if derivatives is None:
        return 0.0
    long_value = max(0.0, derivatives.long_liquidation or 0.0)
    short_value = max(0.0, derivatives.short_liquidation or 0.0)
    return math.log1p(long_value + short_value)


def _base_symbol(symbol: str) -> str:
    base = symbol.upper()
    for suffix in ("USDT", "USDC", "BUSD", "USD"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def _symbol_family(symbol: str) -> str:
    base = _base_symbol(symbol)
    normalized = base.lstrip("0123456789")
    if base in MEME_BASES or normalized in MEME_BASES:
        return "meme"
    if normalized in MAJOR_BASES:
        return "major"
    return "alt"


def _intent_regime(reason: str) -> str:
    if "regime=trend" in reason:
        return "trend"
    if "regime=mixed" in reason:
        return "mixed"
    if "regime=chop" in reason:
        return "chop"
    return ""
