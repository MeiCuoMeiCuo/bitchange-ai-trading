from __future__ import annotations

import math

from bitchange.core.types import FeatureSnapshot, MarketSnapshot, ModelPrediction


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1 / (1 + z)
    z = math.exp(value)
    return z / (1 + z)


class FeatureBuilder:
    def __init__(self, base_exchange: str, ewma_alpha: float = 0.08) -> None:
        self.base_exchange = base_exchange.upper()
        self.ewma_alpha = ewma_alpha
        self.last_mid: dict[str, float] = {}
        self.ewma_var: dict[str, float] = {}
        self.mid_history: dict[str, list[float]] = {}
        self.volume_history: dict[str, list[float]] = {}

    def build(self, symbol: str, snapshots: list[MarketSnapshot]) -> FeatureSnapshot:
        relevant = [snap for snap in snapshots if snap.symbol == symbol]
        if not relevant:
            raise ValueError(f"No snapshots for {symbol}")

        base = self._choose_base_snapshot(relevant)
        mid = base.mid
        history = self.mid_history.setdefault(symbol, [])
        prior_history = list(history)
        prev_mid = self.last_mid.get(symbol, mid)
        ret = math.log(mid / prev_mid) if prev_mid > 0 and mid > 0 else 0.0
        ret_3 = self._window_return(history, mid, 3)
        ret_10 = self._window_return(history, mid, 10)
        prev_var = self.ewma_var.get(symbol, 0.0)
        var = self.ewma_alpha * ret * ret + (1 - self.ewma_alpha) * prev_var

        self.last_mid[symbol] = mid
        self.ewma_var[symbol] = var
        history.append(mid)
        if len(history) > 60:
            del history[:-60]

        bid_size = max(base.bid_size, 0.0)
        ask_size = max(base.ask_size, 0.0)
        imbalance = 0.0
        if bid_size + ask_size > 0:
            imbalance = (bid_size - ask_size) / (bid_size + ask_size)

        other_mids = [snap.mid for snap in relevant if snap.exchange.upper() != self.base_exchange]
        cross_spread = 0.0
        if other_mids and mid > 0:
            cross_spread = (sum(other_mids) / len(other_mids) - mid) / mid

        max_spread_pct = max(snap.spread_pct for snap in relevant)
        volatility = math.sqrt(max(var, 0.0))
        trend_strength = self._trend_strength(history, ret_3, ret_10, volatility)
        trend_quality, whipsaw_score = self._trend_quality(history)
        range_position = self._range_position(history, mid)
        regime = self._classify_regime(
            ret,
            ret_10,
            trend_strength,
            volatility,
            cross_spread,
        )
        volume_proxy = self._volume_proxy(relevant, mid)
        volume_history = self.volume_history.setdefault(symbol, [])
        avg_volume_proxy = (
            sum(volume_history[-20:]) / len(volume_history[-20:])
            if volume_history[-20:]
            else volume_proxy
        )
        recent_window = prior_history[-20:] + [mid]
        local_window = prior_history[-3:] + [mid]
        previous_mid = prior_history[-1] if prior_history else mid
        recent_high = max(prior_history[-20:]) if prior_history[-20:] else mid
        recent_low = min(prior_history[-20:]) if prior_history[-20:] else mid

        features = FeatureSnapshot(
            symbol=symbol,
            timestamp=base.timestamp,
            base_exchange=base.exchange,
            mid_price=mid,
            return_1=ret,
            ewma_volatility=volatility,
            order_book_imbalance=imbalance,
            cross_exchange_spread=cross_spread,
            max_spread_pct=max_spread_pct,
            market_regime=regime,
            return_3=ret_3,
            return_10=ret_10,
            trend_strength=trend_strength,
            trend_quality=trend_quality,
            whipsaw_score=whipsaw_score,
            range_position=range_position,
            raw={
                "exchanges": [snap.exchange for snap in relevant],
                "open_price": previous_mid,
                "high_price": max(local_window),
                "low_price": min(local_window),
                "close_price": mid,
                "quote_volume": volume_proxy,
                "avg_quote_volume": avg_volume_proxy,
                "history_bars": len(prior_history),
                "mid_history": prior_history[-59:] + [mid],
                "recent_high": max(recent_window) if recent_window else mid,
                "recent_low": min(recent_window) if recent_window else mid,
                "prior_recent_high": recent_high,
                "prior_recent_low": recent_low,
            },
        )
        volume_history.append(volume_proxy)
        if len(volume_history) > 60:
            del volume_history[:-60]
        return features

    def _choose_base_snapshot(self, snapshots: list[MarketSnapshot]) -> MarketSnapshot:
        for snapshot in snapshots:
            if snapshot.exchange.upper() == self.base_exchange:
                return snapshot
        return snapshots[0]

    def _window_return(self, history: list[float], mid: float, lookback: int) -> float:
        if len(history) < lookback:
            return 0.0
        base = history[-lookback]
        if base <= 0 or mid <= 0:
            return 0.0
        return math.log(mid / base)

    def _trend_strength(
        self,
        history: list[float],
        ret_3: float,
        ret_10: float,
        volatility: float,
    ) -> float:
        sample = history[-12:]
        if len(sample) < 6:
            return 0.0

        direction_return = ret_10 if abs(ret_10) >= abs(ret_3) else ret_3
        if abs(direction_return) < 1e-9:
            return 0.0

        direction = 1.0 if direction_return > 0 else -1.0
        returns = [
            math.log(sample[index] / sample[index - 1])
            for index in range(1, len(sample))
            if sample[index] > 0 and sample[index - 1] > 0
        ]
        if not returns:
            return 0.0

        aligned = sum(1 for value in returns if value * direction > 0) / len(returns)
        magnitude = min(1.0, abs(direction_return) / max(volatility * 3.0, 0.003))
        return 0.6 * aligned + 0.4 * magnitude

    def _trend_quality(self, history: list[float], lookback: int = 12) -> tuple[float, float]:
        sample = history[-lookback:]
        if len(sample) < 6:
            return 0.5, 0.5

        returns = [
            math.log(sample[index] / sample[index - 1])
            for index in range(1, len(sample))
            if sample[index] > 0 and sample[index - 1] > 0
        ]
        if len(returns) < 2:
            return 0.5, 0.5

        path = sum(abs(value) for value in returns)
        displacement = abs(math.log(sample[-1] / sample[0])) if sample[0] > 0 else 0.0
        efficiency = displacement / path if path > 1e-12 else 0.0
        direction_changes = sum(
            1
            for index in range(1, len(returns))
            if returns[index] * returns[index - 1] < 0
        ) / (len(returns) - 1)

        trend_quality = 0.7 * efficiency + 0.3 * (1.0 - direction_changes)
        whipsaw_score = 0.65 * (1.0 - efficiency) + 0.35 * direction_changes
        return (
            max(0.0, min(1.0, trend_quality)),
            max(0.0, min(1.0, whipsaw_score)),
        )

    def _range_position(
        self,
        history: list[float],
        mid: float,
        lookback: int = 20,
    ) -> float:
        sample = history[-lookback:]
        if len(sample) < 5:
            return 0.5

        low = min(sample)
        high = max(sample)
        if high <= low:
            return 0.5

        return max(0.0, min(1.0, (mid - low) / (high - low)))

    def _volume_proxy(self, snapshots: list[MarketSnapshot], mid: float) -> float:
        reported_volume = max((snap.volume_24h for snap in snapshots), default=0.0)
        if reported_volume > 0:
            return reported_volume
        return sum(max(0.0, snap.bid_size + snap.ask_size) * mid for snap in snapshots)

    def _classify_regime(
        self,
        ret: float,
        ret_10: float,
        trend_strength: float,
        vol: float,
        spread: float,
    ) -> str:
        if vol > 0.004:
            return "high_vol"
        if abs(spread) > 0.0015:
            return "cross_exchange_dislocation"
        if trend_strength >= 0.65 and abs(ret_10) > max(vol * 2.0, 0.002):
            return "trend"
        if abs(ret) > max(vol * 1.5, 0.001):
            return "trend"
        return "normal"


class SimplePredictionModel:
    """A transparent baseline model, not a production alpha model."""

    def __init__(self, horizon_seconds: int = 300) -> None:
        self.horizon_seconds = horizon_seconds

    def predict(
        self,
        features: FeatureSnapshot,
        coin_type: str | None = None,
    ) -> ModelPrediction:
        trend_return = (
            features.return_10
            if abs(features.return_10) >= abs(features.return_3)
            else features.return_3
        )
        model_family = coin_type or "default"
        score = self._typed_score(features, model_family)
        score = max(-5.0, min(5.0, score))
        score, exhaustion_reason = self._adjust_for_exhaustion(features, score)
        score, edge_reversal_reason = self._adjust_for_edge_reversal(features, score)

        raw_up = math.exp(score)
        raw_down = math.exp(-score)
        raw_flat = 1.25
        total = raw_up + raw_down + raw_flat
        prob_up = raw_up / total
        prob_down = raw_down / total
        prob_flat = raw_flat / total

        directional_edge = prob_up - prob_down
        expected_return = directional_edge * max(features.ewma_volatility, 0.0007)
        confidence = min(
            0.95,
            abs(directional_edge) * 0.62
            + min(features.ewma_volatility * 18, 0.10)
            + min(features.trend_strength * 0.16, 0.16)
            + min(features.trend_quality * 0.08, 0.08)
            - min(features.whipsaw_score * 0.10, 0.10),
        )
        if model_family in {"meme_high_vol", "new_listing", "liquidation_driven"}:
            confidence += min(max(features.ewma_volatility - 0.003, 0.0) * 8.0, 0.06)
            confidence -= min(features.whipsaw_score * 0.04, 0.04)
        elif model_family in {"major", "large_alt"}:
            confidence += min(features.trend_strength * 0.04, 0.04)
            if features.trend_quality < 0.55:
                confidence -= 0.05
        elif model_family == "range_chop":
            confidence *= 0.72
            expected_return *= 0.65
        elif model_family == "thin_liquidity":
            confidence *= 0.55
            expected_return *= 0.55

        if directional_edge > 0 and features.range_position >= 0.95:
            confidence -= 0.08
            expected_return *= 0.75
        elif directional_edge < 0 and features.range_position <= 0.05:
            confidence -= 0.08
            expected_return *= 0.75
        if exhaustion_reason:
            confidence *= 0.65
            expected_return *= 0.65
        if edge_reversal_reason:
            confidence *= 0.72
            expected_return *= 0.72
        confidence = max(0.0, confidence)

        slippage_risk = "low"
        if features.max_spread_pct > 0.002:
            slippage_risk = "high"
        elif features.max_spread_pct > 0.001:
            slippage_risk = "medium"

        reasons = [
            f"return_1={features.return_1:.6f}",
            f"return_3={features.return_3:.6f}",
            f"return_10={features.return_10:.6f}",
            f"trend_strength={features.trend_strength:.3f}",
            f"trend_quality={features.trend_quality:.3f}",
            f"whipsaw_score={features.whipsaw_score:.3f}",
            f"range_position={features.range_position:.3f}",
            f"imbalance={features.order_book_imbalance:.3f}",
            f"cross_spread={features.cross_exchange_spread:.6f}",
            f"vol={features.ewma_volatility:.6f}",
            f"regime={features.market_regime}",
            f"coin_type_model={model_family}",
        ]
        if exhaustion_reason:
            reasons.append(exhaustion_reason)
        if edge_reversal_reason:
            reasons.append(edge_reversal_reason)

        return ModelPrediction(
            symbol=features.symbol,
            timestamp=features.timestamp,
            horizon_seconds=self.horizon_seconds,
            direction_prob={
                "up": prob_up,
                "down": prob_down,
                "flat": prob_flat,
            },
            expected_return=expected_return,
            predicted_volatility=features.ewma_volatility,
            market_regime=features.market_regime,
            slippage_risk=slippage_risk,
            confidence=confidence,
            reasons=reasons,
            trend_return=trend_return,
            trend_strength=features.trend_strength,
            model_name="simple",
        )

    def _typed_score(self, features: FeatureSnapshot, coin_type: str) -> float:
        if coin_type in {"meme_high_vol", "new_listing"}:
            return (
                290.0 * features.return_1
                + 210.0 * features.return_3
                + 70.0 * features.return_10
                + 1.20 * features.order_book_imbalance
                + 460.0 * features.cross_exchange_spread
                - 0.35 * features.whipsaw_score
            )
        if coin_type == "liquidation_driven":
            return (
                250.0 * features.return_1
                + 190.0 * features.return_3
                + 100.0 * features.return_10
                + 1.05 * features.order_book_imbalance
                + 420.0 * features.cross_exchange_spread
            )
        if coin_type == "trend_high_vol":
            return (
                190.0 * features.return_1
                + 170.0 * features.return_3
                + 150.0 * features.return_10
                + 0.70 * features.order_book_imbalance
                + 340.0 * features.cross_exchange_spread
                + 0.35 * features.trend_strength
                - 0.25 * features.whipsaw_score
            )
        if coin_type in {"major", "large_alt"}:
            return (
                130.0 * features.return_1
                + 150.0 * features.return_3
                + 180.0 * features.return_10
                + 0.45 * features.order_book_imbalance
                + 260.0 * features.cross_exchange_spread
                + 0.25 * features.trend_strength
            )
        if coin_type == "range_chop":
            return (
                120.0 * features.return_1
                + 90.0 * features.return_3
                + 45.0 * features.return_10
                + 0.45 * features.order_book_imbalance
                + 180.0 * features.cross_exchange_spread
                - 0.55 * features.whipsaw_score
            )
        if coin_type == "thin_liquidity":
            return (
                80.0 * features.return_1
                + 70.0 * features.return_3
                + 40.0 * features.return_10
                + 0.25 * features.order_book_imbalance
                + 120.0 * features.cross_exchange_spread
                - 0.65 * features.max_spread_pct * 100.0
            )
        return (
            220.0 * features.return_1
            + 160.0 * features.return_3
            + 110.0 * features.return_10
            + 0.9 * features.order_book_imbalance
            + 380.0 * features.cross_exchange_spread
        )

    def _adjust_for_exhaustion(
        self,
        features: FeatureSnapshot,
        score: float,
    ) -> tuple[float, str]:
        """Dampen signals that chase a stretched move after the first reversal bar."""

        move_threshold = 0.08
        rebound_threshold = 0.003
        edge_threshold = 0.25
        min_volatility = 0.012
        if features.ewma_volatility < min_volatility:
            return score, ""

        rebound_after_selloff = (
            score < 0
            and features.return_10 <= -move_threshold
            and features.range_position <= edge_threshold
            and max(features.return_1, features.return_3) >= rebound_threshold
        )
        pullback_after_blowoff = (
            score > 0
            and features.return_10 >= move_threshold
            and features.range_position >= 1.0 - edge_threshold
            and min(features.return_1, features.return_3) <= -rebound_threshold
        )
        if rebound_after_selloff:
            return (
                score * 0.35,
                "exhaustion_short_guard=on; stretched selloff is rebounding",
            )
        if pullback_after_blowoff:
            return (
                score * 0.35,
                "exhaustion_long_guard=on; stretched pump is pulling back",
            )
        return score, ""

    def _adjust_for_edge_reversal(
        self,
        features: FeatureSnapshot,
        score: float,
    ) -> tuple[float, str]:
        move_threshold = 0.018
        opposite_bar_threshold = 0.002
        edge_threshold = 0.82
        min_volatility = 0.0025
        if features.ewma_volatility < min_volatility:
            return score, ""

        long_edge_reversal = (
            score > 0
            and features.return_10 >= move_threshold
            and features.return_1 <= -opposite_bar_threshold
            and features.range_position >= edge_threshold
        )
        short_edge_reversal = (
            score < 0
            and features.return_10 <= -move_threshold
            and features.return_1 >= opposite_bar_threshold
            and features.range_position <= 1.0 - edge_threshold
        )
        if long_edge_reversal:
            return (
                score * 0.55,
                "edge_reversal_long_guard=on; local high is pulling back",
            )
        if short_edge_reversal:
            return (
                score * 0.55,
                "edge_reversal_short_guard=on; local low is rebounding",
            )
        return score, ""
