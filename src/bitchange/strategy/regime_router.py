from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from bitchange.core.types import FeatureSnapshot


@dataclass(frozen=True)
class RegimeSignal:
    regime: str
    adx: float
    choppiness: float
    history_bars: int = 0
    ready: bool = True


class RegimeRouter:
    def __init__(self, period: int = 14) -> None:
        self.period = period

    def classify(self, features: FeatureSnapshot) -> str:
        return self.signal(features).regime

    def signal(self, features: FeatureSnapshot) -> RegimeSignal:
        history = _mid_history(features)
        if len(history) < self.period + 1:
            return RegimeSignal(
                regime="mixed",
                adx=0.0,
                choppiness=50.0,
                history_bars=len(history),
                ready=False,
            )
        adx = adx14(history, self.period)
        choppiness = choppiness_index14(history, self.period)
        if adx > 25.0 and choppiness < 50.0:
            regime = "trend"
        elif choppiness > 61.8:
            regime = "chop"
        else:
            regime = "mixed"
        return RegimeSignal(
            regime=regime,
            adx=adx,
            choppiness=choppiness,
            history_bars=len(history),
            ready=True,
        )


def adx14(mid_history: Iterable[float], period: int = 14) -> float:
    prices = _clean_prices(mid_history)
    if len(prices) < period + 1:
        return 0.0

    changes = [prices[index] - prices[index - 1] for index in range(1, len(prices))]
    true_ranges = [abs(value) for value in changes]
    positive_dm = [max(value, 0.0) for value in changes]
    negative_dm = [max(-value, 0.0) for value in changes]

    dx_values = []
    for end in range(period, len(true_ranges) + 1):
        tr_sum = sum(true_ranges[end - period:end])
        if tr_sum <= 1e-12:
            dx_values.append(0.0)
            continue
        plus_di = 100.0 * sum(positive_dm[end - period:end]) / tr_sum
        minus_di = 100.0 * sum(negative_dm[end - period:end]) / tr_sum
        denominator = plus_di + minus_di
        dx_values.append(
            0.0 if denominator <= 1e-12 else 100.0 * abs(plus_di - minus_di) / denominator
        )

    if not dx_values:
        return 0.0
    sample = dx_values[-period:]
    return sum(sample) / len(sample)


def choppiness_index14(mid_history: Iterable[float], period: int = 14) -> float:
    prices = _clean_prices(mid_history)
    if len(prices) < period + 1:
        return 50.0
    sample = prices[-(period + 1):]
    path = sum(abs(sample[index] - sample[index - 1]) for index in range(1, len(sample)))
    price_range = max(sample) - min(sample)
    if path <= 1e-12:
        return 100.0
    if price_range <= 1e-12:
        return 100.0
    value = 100.0 * math.log10(path / price_range) / math.log10(period)
    return max(0.0, min(100.0, value))


def _mid_history(features: FeatureSnapshot) -> list[float]:
    raw_history = (features.raw or {}).get("mid_history", [])
    if isinstance(raw_history, list):
        prices = _clean_prices(raw_history)
    else:
        prices = []
    if not prices or prices[-1] != features.mid_price:
        prices.append(features.mid_price)
    return prices


def _clean_prices(values: Iterable[float]) -> list[float]:
    prices = []
    for value in values:
        try:
            price = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(price) and price > 0:
            prices.append(price)
    return prices
