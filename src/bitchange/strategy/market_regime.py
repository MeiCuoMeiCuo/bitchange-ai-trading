from __future__ import annotations

from dataclasses import dataclass, replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, TradeAction, TradeIntent


@dataclass(frozen=True)
class MarketRegimeContext:
    timestamp: float = 0.0
    symbols: int = 0
    breadth_score: float = 0.0
    positive_ratio: float = 0.5
    weighted_return: float = 0.0
    major_breadth_score: float = 0.0
    major_positive_ratio: float = 0.5
    major_weighted_return: float = 0.0
    avg_efficiency: float = 0.0
    turbulence_score: float = 0.0
    trap_ratio: float = 0.0
    avg_drawdown: float = 0.0


@dataclass(frozen=True)
class MarketRegimeSnapshot:
    state: str
    score: float
    risk_multiplier: float
    score_add: float
    block_direction: str
    major_block_direction: str
    breadth_score: float
    major_breadth_score: float
    major_weighted_return: float
    trap_ratio: float
    turbulence_score: float
    avg_efficiency: float
    avg_drawdown: float
    notes: list[str]


class MarketRegimeGuard:
    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        context: MarketRegimeContext | None,
    ) -> tuple[TradeIntent, MarketRegimeSnapshot | None]:
        if not self.config.market_regime_guard_enabled or intent.action == TradeAction.HOLD:
            return intent, None
        if context is None:
            return intent, None

        snapshot = self.snapshot(intent, features, context)
        hard_block_reason = self._hard_direction_block_reason(intent, snapshot)
        if hard_block_reason:
            return replace(
                intent,
                action=TradeAction.HOLD,
                reason=f"{intent.reason}; {hard_block_reason}",
            ), snapshot

        if snapshot.state == "BLOCKED" and not self._strong_clean_signal(intent, features):
            return replace(
                intent,
                action=TradeAction.HOLD,
                reason=(
                    f"{intent.reason}; market regime blocked entry: "
                    f"state={snapshot.state}, score={snapshot.score:.3f}, "
                    f"block_direction={snapshot.block_direction}, "
                    f"breadth={snapshot.breadth_score:.3f}, "
                    f"trap={snapshot.trap_ratio:.3f}, "
                    f"turbulence={snapshot.turbulence_score:.3f}, "
                    f"efficiency={snapshot.avg_efficiency:.3f}, "
                    f"drawdown={snapshot.avg_drawdown:.3f}, "
                    f"notes={','.join(snapshot.notes)}"
                ),
            ), snapshot

        if snapshot.state == "DEFENSIVE":
            if (
                self.config.opportunity_scoring_enabled
                and intent.opportunity_score
                < self.config.min_opportunity_score + snapshot.score_add
                and not self._strong_clean_signal(intent, features)
            ):
                return replace(
                    intent,
                    action=TradeAction.HOLD,
                    reason=(
                        "Market regime defensive quality gate blocked entry "
                        f"(score={intent.opportunity_score:.1f}, "
                        f"required={self.config.min_opportunity_score + snapshot.score_add:.1f}, "
                        f"regime_score={snapshot.score:.3f})."
                    ),
                ), snapshot

            return replace(
                intent,
                risk_fraction=intent.risk_fraction * snapshot.risk_multiplier,
                reason=(
                    f"{intent.reason}; market regime defensive: "
                    f"score={snapshot.score:.3f}, "
                    f"risk_multiplier={snapshot.risk_multiplier:.2f}, "
                    f"notes={','.join(snapshot.notes)}"
                ),
            ), snapshot

        return replace(
            intent,
            reason=(
                f"{intent.reason}; market regime normal: "
                f"score={snapshot.score:.3f}, breadth={snapshot.breadth_score:.3f}"
            ),
        ), snapshot

    def snapshot(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        context: MarketRegimeContext,
    ) -> MarketRegimeSnapshot:
        direction = -1.0 if intent.action == TradeAction.OPEN_SHORT else 1.0
        direction_against = _clamp(-context.breadth_score * direction, 0.0, 1.0)
        broad_stress = _clamp(abs(context.breadth_score), 0.0, 1.0)
        chop_stress = _clamp(
            context.turbulence_score
            * _clamp(
                (
                    self.config.regime_chop_efficiency_threshold
                    - context.avg_efficiency
                )
                / max(self.config.regime_chop_efficiency_threshold, 1e-9),
                0.0,
                1.0,
            ),
            0.0,
            1.0,
        )
        trap_stress = _clamp(
            context.trap_ratio / max(self.config.regime_trap_ratio_threshold, 1e-9),
            0.0,
            1.0,
        )
        drawdown_stress = _clamp((context.avg_drawdown - 0.18) / 0.45, 0.0, 1.0)

        score = _clamp(
            direction_against * 0.34
            + broad_stress * 0.12
            + chop_stress * 0.26
            + trap_stress * 0.16
            + drawdown_stress * 0.12,
            0.0,
            1.0,
        )

        notes = []
        if direction_against > 0.20:
            notes.append("direction_against_breadth")
        if chop_stress > 0.35:
            notes.append("high_vol_low_efficiency")
        if trap_stress > 0.50:
            notes.append("broad_wick_traps")
        if drawdown_stress > 0.40:
            notes.append("broad_drawdown")

        state = "NORMAL"
        if score >= self.config.regime_block_score:
            state = "BLOCKED"
        elif score >= self.config.regime_defensive_score:
            state = "DEFENSIVE"

        if state == "BLOCKED":
            risk_multiplier = 0.0
        elif state == "DEFENSIVE":
            progress = _clamp(
                (score - self.config.regime_defensive_score)
                / max(
                    self.config.regime_block_score - self.config.regime_defensive_score,
                    1e-9,
                ),
                0.0,
                1.0,
            )
            risk_multiplier = _clamp(
                1.0 - progress * (1.0 - self.config.regime_min_risk_multiplier),
                self.config.regime_min_risk_multiplier,
                1.0,
            )
        else:
            risk_multiplier = 1.0

        block_direction = "both" if chop_stress > 0.70 or trap_stress > 0.85 else ""
        if not block_direction and direction_against > 0:
            block_direction = "long" if direction > 0 else "short"

        major_block_direction = ""
        if (
            context.major_weighted_return
            <= self.config.regime_major_trend_block_long_below
        ):
            major_block_direction = "long"
        elif (
            context.major_weighted_return
            >= self.config.regime_major_trend_block_short_above
        ):
            major_block_direction = "short"

        return MarketRegimeSnapshot(
            state=state,
            score=score,
            risk_multiplier=risk_multiplier,
            score_add=self.config.regime_score_add * score,
            block_direction=block_direction,
            major_block_direction=major_block_direction,
            breadth_score=context.breadth_score,
            major_breadth_score=context.major_breadth_score,
            major_weighted_return=context.major_weighted_return,
            trap_ratio=context.trap_ratio,
            turbulence_score=context.turbulence_score,
            avg_efficiency=context.avg_efficiency,
            avg_drawdown=context.avg_drawdown,
            notes=notes,
        )

    def _strong_clean_signal(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        return (
            intent.opportunity_score >= self.config.regime_strong_signal_score
            and features.trend_strength >= 0.82
            and features.trend_quality >= 0.68
            and features.whipsaw_score <= 0.34
        )

    def _hard_direction_block_reason(
        self,
        intent: TradeIntent,
        snapshot: MarketRegimeSnapshot,
    ) -> str:
        if not self.config.regime_hard_block_direction_enabled:
            return ""
        direction = "long" if intent.action == TradeAction.OPEN_LONG else "short"
        if snapshot.major_block_direction in {direction, "both"}:
            return (
                "market regime hard-blocked entry because major-market trend "
                f"is against {direction} "
                f"(major_return={snapshot.major_weighted_return:.4f}, "
                f"major_breadth={snapshot.major_breadth_score:.3f}, "
                f"block_direction={snapshot.major_block_direction})."
            )
        if snapshot.block_direction not in {direction, "both"}:
            return ""
        if (
            abs(snapshot.breadth_score)
            < self.config.regime_direction_block_min_breadth
        ):
            return ""
        return (
            "market regime hard-blocked entry because broad market breadth "
            f"is against {direction} "
            f"(breadth={snapshot.breadth_score:.3f}, "
            f"block_direction={snapshot.block_direction})."
        )


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
