from __future__ import annotations

from dataclasses import dataclass, replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import TradeAction, TradeIntent


@dataclass(frozen=True)
class VariantAllocationSnapshot:
    risk_multiplier: float
    recent_net_pnl: float
    win_rate: float
    loss_streak: int
    blocked: bool
    reason: str


class VariantAllocator:
    def __init__(self, config: StrategyConfig) -> None:
        self.config = config

    def apply(
        self,
        intent: TradeIntent,
        closed_trades: list[dict[str, float | str]],
        partial_closes: list[dict[str, float | str]] | None = None,
    ) -> tuple[TradeIntent, VariantAllocationSnapshot | None]:
        if not self.config.variant_allocator_enabled or intent.action == TradeAction.HOLD:
            return intent, None

        snapshot = self.snapshot(closed_trades, partial_closes or [])
        if snapshot is None:
            return intent, None

        if snapshot.blocked and not self._strong_signal(intent):
            return replace(
                intent,
                action=TradeAction.HOLD,
                reason=(
                    f"{intent.reason}; variant allocator blocked entry: "
                    f"net={snapshot.recent_net_pnl:.2f}, "
                    f"win_rate={snapshot.win_rate:.2%}, "
                    f"loss_streak={snapshot.loss_streak}, reason={snapshot.reason}"
                ),
            ), snapshot

        if snapshot.risk_multiplier < 0.999:
            return replace(
                intent,
                risk_fraction=intent.risk_fraction * snapshot.risk_multiplier,
                reason=(
                    f"{intent.reason}; variant allocator risk multiplier="
                    f"{snapshot.risk_multiplier:.2f} "
                    f"(net={snapshot.recent_net_pnl:.2f}, "
                    f"win_rate={snapshot.win_rate:.2%}, "
                    f"loss_streak={snapshot.loss_streak})"
                ),
            ), snapshot

        return intent, snapshot

    def snapshot(
        self,
        closed_trades: list[dict[str, float | str]],
        partial_closes: list[dict[str, float | str]],
    ) -> VariantAllocationSnapshot | None:
        nets = _trade_nets(closed_trades) + _trade_nets(partial_closes)
        lookback = max(1, self.config.variant_allocator_lookback_trades)
        recent = nets[-lookback:]
        if len(recent) < self.config.variant_allocator_min_trades:
            return None

        recent_net = sum(recent)
        win_rate = sum(1 for value in recent if value > 0) / len(recent)
        loss_streak = 0
        for value in reversed(recent):
            if value < 0:
                loss_streak += 1
            else:
                break

        net_shortfall = max(0.0, self.config.variant_allocator_min_net_pnl - recent_net)
        win_shortfall = max(0.0, self.config.variant_allocator_min_win_rate - win_rate)
        pressure = min(1.0, net_shortfall / 24.0 + win_shortfall / 0.35)
        risk_multiplier = 1.0 - pressure * (
            1.0 - self.config.variant_allocator_min_risk_multiplier
        )
        risk_multiplier = max(
            self.config.variant_allocator_min_risk_multiplier,
            min(1.0, risk_multiplier),
        )

        blocked = (
            loss_streak >= self.config.variant_allocator_block_loss_streak
            or (
                recent_net < self.config.variant_allocator_min_net_pnl * 2.0
                and win_rate < self.config.variant_allocator_min_win_rate
            )
        )
        reason = "ok"
        if blocked:
            reason = "loss_streak" if loss_streak >= self.config.variant_allocator_block_loss_streak else "poor_recent_edge"
        elif risk_multiplier < 0.999:
            reason = "reduced_recent_edge"

        return VariantAllocationSnapshot(
            risk_multiplier=risk_multiplier,
            recent_net_pnl=recent_net,
            win_rate=win_rate,
            loss_streak=loss_streak,
            blocked=blocked,
            reason=reason,
        )

    def _strong_signal(self, intent: TradeIntent) -> bool:
        return intent.opportunity_score >= self.config.variant_allocator_strong_signal_score


def _trade_nets(trades: list[dict[str, float | str]]) -> list[float]:
    return [
        float(trade.get("pnl", 0.0)) - float(trade.get("fee", 0.0))
        for trade in trades
    ]
