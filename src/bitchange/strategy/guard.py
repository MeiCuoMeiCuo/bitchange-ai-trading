from __future__ import annotations

from dataclasses import dataclass, replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import FeatureSnapshot, TradeAction, TradeIntent


@dataclass
class SymbolGuardState:
    last_close_at: float = 0.0
    last_loss_at: float = 0.0
    last_loss_side: str = ""
    last_loss_reason: str = ""
    consecutive_losses: int = 0
    session_net_pnl: float = 0.0
    cooldown_until: float = 0.0
    cooldown_reason: str = ""
    active_trade_partial_net: float = 0.0
    entries_opened: int = 0
    last_entry_at: float = 0.0
    recent_trade_nets: list[float] | None = None


class TradeGuard:
    """Stateful entry guard that reacts to recent paper-trading outcomes."""

    def __init__(self, config: StrategyConfig) -> None:
        self.config = config
        self._states: dict[str, SymbolGuardState] = {}
        self._total_entries = 0

    def begin_cycle(self) -> None:
        """Reset the per-cycle entry budget at the start of each decision scan.

        ``max_entries_per_run`` caps how many *new* positions may be opened in
        a single scan over the universe. Without this reset the counter grows
        for the lifetime of the process, so a long-running live bot would stop
        opening positions forever after the cap is first reached. Call this
        once per polling cycle (one pass over all symbols) before evaluating
        intents.
        """

        self._total_entries = 0

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        remaining_seconds: int | None = None,
    ) -> TradeIntent:
        if intent.action == TradeAction.HOLD:
            return intent

        if intent.created_by in {
            "high_vol_scalp_candidate",
            "high_vol_continuation_candidate",
        }:
            return self._hold(
                intent,
                "High-vol fast candidate blocked because derivatives validation "
                "did not promote it to a trade.",
            )

        if (
            self.config.max_take_profit_pct > 0
            and intent.take_profit_pct > self.config.max_take_profit_pct
        ):
            intent = replace(
                intent,
                take_profit_pct=self.config.max_take_profit_pct,
                reason=(
                    f"{intent.reason}; capped take_profit for fast 5x exit "
                    f"(tp={self.config.max_take_profit_pct:.4f})"
                ),
            )

        if (
            self.config.min_take_profit_pct > 0
            and intent.take_profit_pct < self.config.min_take_profit_pct
        ):
            return self._hold(
                intent,
                "Entry blocked because the target is too thin for fee-aware "
                f"trading (take_profit={intent.take_profit_pct:.4f}).",
            )

        if (
            self.config.max_entries_per_run > 0
            and self._total_entries >= self.config.max_entries_per_run
        ):
            return self._hold(
                intent,
                "Entry blocked because the cycle-level trade limit has been reached.",
            )

        if (
            self.config.max_opposing_order_book_imbalance > 0
            and self._has_opposing_order_book_pressure(intent, features)
            and not self._has_opportunity_override(intent)
            and not self._has_fast_continuation_override(intent, features)
        ):
            return self._hold(
                intent,
                "Entry blocked because the order book is leaning against the trade "
                f"(imbalance={features.order_book_imbalance:.3f}).",
            )

        if (
            self.config.max_chase_range_position > 0
            and self.config.max_chase_return_10 > 0
            and self._is_late_breakout_chase(intent, features)
            and not self._has_opportunity_override(intent)
            and not self._has_fast_continuation_override(intent, features)
        ):
            return self._hold(
                intent,
                "Entry blocked because price is already extended at the short-term "
                f"range edge (range_position={features.range_position:.3f}, "
                f"return_10={features.return_10:.4f}).",
            )

        if (
            self._is_exhaustion_chase(intent, features)
            and not self._has_fast_continuation_override(intent, features)
        ):
            return self._hold(
                intent,
                "Entry blocked because the stretched move is showing an "
                "exhaustion reversal "
                f"(range_position={features.range_position:.3f}, "
                f"return_1={features.return_1:.4f}, "
                f"return_10={features.return_10:.4f}).",
            )

        if self._is_edge_reversal_chase(intent, features):
            multiplier = max(
                0.0,
                min(1.0, self.config.edge_reversal_risk_multiplier),
            )
            return replace(
                intent,
                risk_fraction=intent.risk_fraction * multiplier,
                reason=(
                    f"{intent.reason}; edge reversal risk multiplier="
                    f"{multiplier:.2f} because price is at the local range "
                    "edge while the latest bar is reversing against the trade "
                    f"(range_position={features.range_position:.3f}, "
                    f"return_1={features.return_1:.4f}, "
                    f"return_10={features.return_10:.4f}, "
                    f"score={intent.opportunity_score:.1f})"
                ),
            )

        if self._is_underqualified_clean_short(intent, features):
            return self._hold(
                intent,
                "Short entry blocked because clean-trend shorts require a stronger "
                f"opportunity score (quality={features.trend_quality:.3f}, "
                f"score={intent.opportunity_score:.1f}, "
                f"required={self.config.short_clean_trend_min_score:.1f}).",
            )

        if self._is_high_vol_regime_without_symbol_volatility(intent, features):
            return self._hold(
                intent,
                "Entry blocked because high-volatility market regime lacks "
                "symbol-level volatility confirmation "
                f"(ewma_vol={features.ewma_volatility:.4f}, "
                f"required={self.config.high_vol_regime_min_symbol_volatility:.4f}, "
                f"score={intent.opportunity_score:.1f}).",
            )

        if self._is_too_chaotic_for_entry(intent, features):
            return self._hold(
                intent,
                "Entry blocked because short-term volatility is too explosive "
                "for a controlled 5x entry "
                f"(ewma_vol={features.ewma_volatility:.4f}, "
                f"max={self.config.max_entry_ewma_volatility:.4f}).",
            )

        if (
            self.config.max_entry_spread_pct > 0
            and features.max_spread_pct > self.config.max_entry_spread_pct
        ):
            return self._hold(
                intent,
                "Entry blocked because cross-source spread is too wide "
                f"(spread={features.max_spread_pct:.5f}).",
            )

        if (
            self.config.min_trend_quality > 0
            and features.trend_quality < self.config.min_trend_quality
            and not (
                self._has_quality_override(
                    intent,
                    self.config.min_trend_quality - features.trend_quality,
                )
                or self._has_fast_momentum_override(intent, features)
                or self._has_fast_continuation_override(intent, features)
            )
        ):
            return self._hold(
                intent,
                "Entry blocked because trend quality is too low "
                f"(quality={features.trend_quality:.3f}).",
            )

        if (
            self.config.max_whipsaw_score > 0
            and features.whipsaw_score > self.config.max_whipsaw_score
            and not (
                self._has_quality_override(
                    intent,
                    features.whipsaw_score - self.config.max_whipsaw_score,
                )
                or self._has_fast_momentum_override(intent, features)
                or self._has_fast_continuation_override(intent, features)
            )
        ):
            return self._hold(
                intent,
                "Entry blocked because recent price path is too choppy "
                f"(whipsaw={features.whipsaw_score:.3f}).",
            )

        if (
            remaining_seconds is not None
            and self.config.entry_cutoff_before_end_seconds > 0
            and remaining_seconds <= self.config.entry_cutoff_before_end_seconds
        ):
            return self._hold(
                intent,
                "Entry blocked because the simulation is too close to the end "
                "for an hourly-hold setup.",
            )

        state = self._states.get(intent.symbol)
        if state is None:
            return intent

        if (
            self.config.max_entries_per_symbol > 0
            and state.entries_opened >= self.config.max_entries_per_symbol
        ):
            return self._hold(
                intent,
                "Entry blocked because the symbol trade limit has been reached.",
            )

        if (
            self.config.entry_cooldown_seconds > 0
            and state.last_entry_at > 0
            and (
                features.timestamp - state.last_entry_at
                < self.config.entry_cooldown_seconds
            )
        ):
            remaining = int(
                self.config.entry_cooldown_seconds
                - (features.timestamp - state.last_entry_at)
            )
            return self._hold(
                intent,
                f"Entry cooldown active for this symbol; {remaining}s remaining.",
            )

        if (
            self.config.symbol_session_loss_limit > 0
            and state.session_net_pnl <= -self.config.symbol_session_loss_limit
        ):
            return self._hold(
                intent,
                "Symbol session loss limit reached "
                f"(net_pnl={state.session_net_pnl:.2f}).",
            )

        if self._fails_rolling_symbol_quality(state, features.timestamp):
            return self._hold(
                intent,
                "Entry blocked because rolling symbol quality is poor "
                f"(recent_net={sum(state.recent_trade_nets or []):.2f}, "
                f"recent_win_rate={self._recent_win_rate(state):.2%}).",
            )

        if features.timestamp < state.cooldown_until:
            remaining = int(state.cooldown_until - features.timestamp)
            return self._hold(
                intent,
                f"Symbol cooldown active after {state.cooldown_reason}; "
                f"{remaining}s remaining.",
            )

        if self._is_recent_reversal_after_loss(intent, state, features.timestamp):
            if not self._passes_reversal_gate(intent, features):
                return self._hold(
                    intent,
                    "Reversal blocked after recent losing trade; waiting for "
                    "higher-confidence trend confirmation.",
                )

        return self._apply_loss_risk_multiplier(intent, state, features.timestamp)

    def _has_opposing_order_book_pressure(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        threshold = self.config.max_opposing_order_book_imbalance
        if intent.action == TradeAction.OPEN_LONG:
            return features.order_book_imbalance < -threshold
        if intent.action == TradeAction.OPEN_SHORT:
            return features.order_book_imbalance > threshold
        return False

    def _has_quality_override(self, intent: TradeIntent, shortfall: float) -> bool:
        return (
            self._has_opportunity_override(intent)
            and self.config.opportunity_quality_override_tolerance > 0
            and shortfall <= self.config.opportunity_quality_override_tolerance
        )

    def _has_opportunity_override(self, intent: TradeIntent) -> bool:
        return (
            self.config.opportunity_scoring_enabled
            and self.config.opportunity_quality_override_min_score > 0
            and intent.opportunity_score >= self.config.opportunity_quality_override_min_score
        )

    def _has_fast_momentum_override(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        if not self._has_opportunity_override(intent):
            return False

        direction = 1.0 if intent.action == TradeAction.OPEN_LONG else -1.0
        aligned_return_3 = features.return_3 * direction
        aligned_return_10 = features.return_10 * direction
        aligned_order_book = features.order_book_imbalance * direction
        min_fast_return_3 = max(self.config.min_trend_return * 5.0, 0.012)
        min_fast_return_10 = max(self.config.min_trend_return * 2.0, 0.006)
        min_score = max(self.config.opportunity_quality_override_min_score, 70.0)
        strong_continuation_return_10 = max(
            self.config.min_trend_return * 6.0,
            0.015,
        )

        fast_impulse = (
            intent.opportunity_score >= min_score
            and features.trend_strength >= self.config.min_trend_strength
            and aligned_return_3 >= min_fast_return_3
            and aligned_return_10 >= min_fast_return_10
            and aligned_order_book >= 0.35
        )
        strong_continuation = (
            intent.opportunity_score >= self.config.tier_a_opportunity_score
            and features.trend_strength >= self.config.min_trend_strength
            and aligned_return_10 >= strong_continuation_return_10
            and aligned_return_3 >= -self.config.min_trend_return
            and aligned_order_book >= 0.45
        )
        derivatives_confirmed_continuation = (
            intent.opportunity_score >= max(self.config.tier_b_opportunity_score, 76.0)
            and features.trend_strength >= self.config.min_trend_strength
            and aligned_return_10 >= strong_continuation_return_10
            and aligned_return_3 >= -self.config.min_trend_return
            and aligned_order_book >= 0.10
        )
        return (
            fast_impulse
            or strong_continuation
            or derivatives_confirmed_continuation
        )

    def _has_fast_continuation_override(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        if not self._is_high_vol_scalp(intent):
            return False
        if (
            "crash_continuation" not in intent.reason
            and "surge_continuation" not in intent.reason
        ):
            return False

        direction = 1.0 if intent.action == TradeAction.OPEN_LONG else -1.0
        aligned_return_10 = features.return_10 * direction
        aligned_return_3 = features.return_3 * direction
        return (
            aligned_return_10
            >= self.config.high_vol_continuation_min_aligned_return_10
            and aligned_return_3
            >= self.config.high_vol_continuation_min_aligned_return_3
            and features.trend_strength
            >= self.config.high_vol_continuation_min_trend_strength
            and features.whipsaw_score
            <= self.config.high_vol_continuation_max_whipsaw
        )

    def _is_late_breakout_chase(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        edge = self.config.max_chase_range_position
        return_10 = self.config.max_chase_return_10
        if intent.action == TradeAction.OPEN_LONG:
            return (
                features.range_position >= edge
                and features.return_10 >= return_10
            )
        if intent.action == TradeAction.OPEN_SHORT:
            return (
                features.range_position <= 1.0 - edge
                and features.return_10 <= -return_10
            )
        return False

    def _is_exhaustion_chase(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        if not self.config.exhaustion_guard_enabled:
            return False
        move_threshold = self.config.exhaustion_return_10
        rebound_threshold = self.config.exhaustion_rebound_return_1
        edge_threshold = self.config.exhaustion_range_edge
        min_volatility = self.config.exhaustion_min_volatility
        if (
            move_threshold <= 0
            or edge_threshold <= 0
            or features.ewma_volatility < min_volatility
        ):
            return False

        if intent.action == TradeAction.OPEN_SHORT:
            return (
                features.return_10 <= -move_threshold
                and features.range_position <= edge_threshold
                and max(features.return_1, features.return_3) >= rebound_threshold
            )
        if intent.action == TradeAction.OPEN_LONG:
            return (
                features.return_10 >= move_threshold
                and features.range_position >= 1.0 - edge_threshold
                and min(features.return_1, features.return_3) <= -rebound_threshold
            )
        return False

    def _is_edge_reversal_chase(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        if not self.config.edge_reversal_guard_enabled:
            return False
        move_threshold = self.config.edge_reversal_return_10
        opposite_bar_threshold = self.config.edge_reversal_opposite_return_1
        edge_threshold = self.config.edge_reversal_range_edge
        min_volatility = self.config.edge_reversal_min_volatility
        bypass_score = self.config.edge_reversal_bypass_score
        if (
            move_threshold <= 0
            or edge_threshold <= 0
            or features.ewma_volatility < min_volatility
        ):
            return False
        if bypass_score > 0 and intent.opportunity_score >= bypass_score:
            return False

        if intent.action == TradeAction.OPEN_LONG:
            return (
                features.return_10 >= move_threshold
                and features.return_1 <= -opposite_bar_threshold
                and features.range_position >= edge_threshold
            )
        if intent.action == TradeAction.OPEN_SHORT:
            return (
                features.return_10 <= -move_threshold
                and features.return_1 >= opposite_bar_threshold
                and features.range_position <= 1.0 - edge_threshold
            )
        return False

    def _is_underqualified_clean_short(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        if self._is_high_vol_scalp(intent):
            return False
        if intent.action != TradeAction.OPEN_SHORT:
            return False
        if (
            self.config.short_clean_trend_min_score <= 0
            or self.config.short_clean_trend_quality <= 0
        ):
            return False
        return (
            features.trend_quality >= self.config.short_clean_trend_quality
            and intent.opportunity_score < self.config.short_clean_trend_min_score
        )

    def _is_high_vol_regime_without_symbol_volatility(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        min_volatility = self.config.high_vol_regime_min_symbol_volatility
        if min_volatility <= 0:
            return False
        if features.market_regime != "high_vol":
            return False
        if features.ewma_volatility >= min_volatility:
            return False
        bypass_score = self.config.high_vol_regime_bypass_score
        return bypass_score <= 0 or intent.opportunity_score < bypass_score

    def _is_too_chaotic_for_entry(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        max_volatility = self.config.max_entry_ewma_volatility
        if self._is_high_vol_scalp(intent):
            scalp_max = self.config.high_vol_scalp_max_entry_ewma_volatility
            if scalp_max > 0:
                max_volatility = scalp_max
        return max_volatility > 0 and features.ewma_volatility > max_volatility

    def _is_high_vol_scalp(self, intent: TradeIntent) -> bool:
        return (
            self.config.high_vol_scalp_enabled
            and intent.created_by == "high_vol_scalp"
        )

    def record_open(self, symbol: str, timestamp: float) -> None:
        state = self._state(symbol)
        state.entries_opened += 1
        state.last_entry_at = timestamp
        self._total_entries += 1

    def record_partials(self, partials: list[dict[str, float | str]]) -> None:
        for partial in partials:
            symbol = str(partial.get("symbol", ""))
            if not symbol:
                continue

            state = self._state(symbol)
            pnl = self._to_float(partial.get("pnl"))
            fee = self._to_float(partial.get("fee"))
            state.active_trade_partial_net += pnl - fee

    def record_close(
        self,
        closed_trade: dict[str, float | str] | None,
        timestamp: float,
    ) -> None:
        if not closed_trade:
            return

        symbol = str(closed_trade.get("symbol", ""))
        if not symbol:
            return

        state = self._state(symbol)
        pnl = self._to_float(closed_trade.get("pnl"))
        fee = self._to_float(closed_trade.get("fee"))
        package_net = pnl - fee + state.active_trade_partial_net
        state.active_trade_partial_net = 0.0
        state.session_net_pnl += package_net
        state.last_close_at = timestamp
        self._record_recent_net(state, package_net)

        reason = str(closed_trade.get("reason", ""))
        side = str(closed_trade.get("side", ""))
        is_loss = package_net < 0 or (reason == "stop_loss" and package_net <= 0)

        if is_loss:
            state.consecutive_losses += 1
            state.last_loss_at = timestamp
            state.last_loss_side = side
            state.last_loss_reason = reason

            if reason == "stop_loss" and self.config.stop_loss_cooldown_seconds > 0:
                self._extend_cooldown(
                    state,
                    timestamp + self.config.stop_loss_cooldown_seconds,
                    "stop loss",
                )

            if (
                self.config.max_consecutive_symbol_losses > 0
                and state.consecutive_losses
                >= self.config.max_consecutive_symbol_losses
                and self.config.symbol_loss_cooldown_seconds > 0
            ):
                self._extend_cooldown(
                    state,
                    timestamp + self.config.symbol_loss_cooldown_seconds,
                    f"{state.consecutive_losses} consecutive losses",
                )
        elif package_net > 0:
            state.consecutive_losses = 0

    def _state(self, symbol: str) -> SymbolGuardState:
        state = self._states.setdefault(symbol, SymbolGuardState())
        if state.recent_trade_nets is None:
            state.recent_trade_nets = []
        return state

    def _record_recent_net(self, state: SymbolGuardState, package_net: float) -> None:
        if state.recent_trade_nets is None:
            state.recent_trade_nets = []
        state.recent_trade_nets.append(package_net)
        lookback = self.config.symbol_quality_lookback_trades
        if lookback > 0 and len(state.recent_trade_nets) > lookback:
            del state.recent_trade_nets[:-lookback]

    def _fails_rolling_symbol_quality(
        self,
        state: SymbolGuardState,
        timestamp: float,
    ) -> bool:
        if not self.config.rolling_symbol_quality_enabled:
            return False
        recent = state.recent_trade_nets or []
        min_trades = self.config.symbol_quality_min_trades
        if min_trades <= 0 or len(recent) < min_trades:
            return False
        failed = False
        if (
            self.config.symbol_quality_min_net_pnl != 0
            and sum(recent) < self.config.symbol_quality_min_net_pnl
        ):
            failed = True
        if (
            self.config.symbol_quality_min_win_rate > 0
            and self._recent_win_rate(state) < self.config.symbol_quality_min_win_rate
        ):
            failed = True
        if not failed:
            return False
        cooldown = self.config.symbol_quality_cooldown_seconds
        return cooldown <= 0 or timestamp - state.last_close_at < cooldown

    def _recent_win_rate(self, state: SymbolGuardState) -> float:
        recent = state.recent_trade_nets or []
        if not recent:
            return 0.0
        return sum(1 for value in recent if value > 0) / len(recent)

    def _is_recent_reversal_after_loss(
        self,
        intent: TradeIntent,
        state: SymbolGuardState,
        timestamp: float,
    ) -> bool:
        if self.config.reverse_after_loss_cooldown_seconds <= 0:
            return False
        if not state.last_loss_side:
            return False
        if timestamp - state.last_loss_at > self.config.reverse_after_loss_cooldown_seconds:
            return False
        return self._intent_side(intent) != state.last_loss_side

    def _passes_reversal_gate(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
    ) -> bool:
        min_confidence = (
            self.config.min_signal_confidence
            + self.config.reverse_after_loss_confidence_boost
        )
        min_trend_strength = max(
            self.config.min_trend_strength,
            self.config.reverse_after_loss_min_trend_strength,
        )
        min_trend_return = max(self.config.min_trend_return * 1.5, self.config.min_trend_return)

        direction = 1.0 if intent.action == TradeAction.OPEN_LONG else -1.0
        aligned_trend_return = features.return_10 * direction
        return (
            intent.confidence >= min_confidence
            and features.trend_strength >= min_trend_strength
            and aligned_trend_return >= min_trend_return
        )

    def _apply_loss_risk_multiplier(
        self,
        intent: TradeIntent,
        state: SymbolGuardState,
        timestamp: float,
    ) -> TradeIntent:
        if state.consecutive_losses <= 0:
            return intent

        if (
            self.config.loss_risk_recovery_seconds > 0
            and timestamp - state.last_loss_at > self.config.loss_risk_recovery_seconds
        ):
            state.consecutive_losses = 0
            return intent

        if self.config.loss_risk_scale_per_loss >= 1.0:
            return intent

        raw_multiplier = self.config.loss_risk_scale_per_loss ** state.consecutive_losses
        multiplier = max(self.config.min_loss_risk_multiplier, raw_multiplier)
        if multiplier >= 0.999:
            return intent

        reason = (
            f"{intent.reason}; reduced risk after {state.consecutive_losses} "
            f"symbol loss(es), multiplier={multiplier:.2f}"
        )
        return replace(
            intent,
            risk_fraction=intent.risk_fraction * multiplier,
            reason=reason,
        )

    def _extend_cooldown(
        self,
        state: SymbolGuardState,
        cooldown_until: float,
        reason: str,
    ) -> None:
        if cooldown_until >= state.cooldown_until:
            state.cooldown_until = cooldown_until
            state.cooldown_reason = reason

    def _hold(self, intent: TradeIntent, reason: str) -> TradeIntent:
        return replace(intent, action=TradeAction.HOLD, reason=reason)

    def _intent_side(self, intent: TradeIntent) -> str:
        if intent.action == TradeAction.OPEN_LONG:
            return "LONG"
        if intent.action == TradeAction.OPEN_SHORT:
            return "SHORT"
        return ""

    def _to_float(self, value: float | str | None) -> float:
        try:
            return float(value or 0.0)
        except (TypeError, ValueError):
            return 0.0
