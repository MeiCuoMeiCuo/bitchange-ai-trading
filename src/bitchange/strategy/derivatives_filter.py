from __future__ import annotations

from dataclasses import replace

from bitchange.core.config import DerivativesConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    TradeAction,
    TradeIntent,
)


class DerivativesSignalFilter:
    def __init__(self, config: DerivativesConfig) -> None:
        self.config = config

    def apply(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        snapshot: DerivativesSnapshot | None,
    ) -> tuple[TradeIntent, DerivativesSnapshot | None]:
        if not self.config.enabled or intent.action == TradeAction.HOLD:
            return intent, snapshot

        if snapshot is None:
            if intent.created_by in {
                "high_vol_scalp_candidate",
                "high_vol_continuation_candidate",
            }:
                return self._hold(
                    intent,
                    "high-vol fast candidate rejected because derivatives data "
                    "is required for validation",
                ), snapshot
            if self.config.require_data:
                return self._hold(intent, "derivatives data is required but missing"), snapshot
            return intent, snapshot

        if self.config.require_data and snapshot.errors:
            return self._hold(
                intent,
                "derivatives data rejected because required metrics returned errors "
                f"({snapshot.errors})",
            ), snapshot

        scalp_reason = self._high_vol_scalp_reason(intent, features, snapshot)
        reason = self._rejection_reason(intent, features, snapshot, scalp_reason)
        if reason:
            return self._hold(intent, reason), snapshot

        if (
            intent.created_by
            in {"high_vol_scalp_candidate", "high_vol_continuation_candidate"}
            and not scalp_reason
        ):
            return self._hold(
                intent,
                "high-vol fast candidate rejected because derivatives metrics did "
                "not validate the setup",
            ), snapshot

        if scalp_reason:
            intent = self._apply_high_vol_scalp(intent, scalp_reason)

        return replace(
            intent,
            reason=(
                f"{intent.reason}; derivatives aligned: "
                f"oi_chg={_fmt(snapshot.open_interest_change_pct)}, "
                f"funding={_fmt(snapshot.funding_rate)}, "
                f"global_lsr={_fmt(snapshot.global_long_short_ratio)}, "
                f"top_pos={_fmt(snapshot.top_trader_position_ratio)}, "
                f"taker={_fmt(snapshot.taker_buy_sell_ratio)}"
            ),
        ), snapshot

    def _rejection_reason(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        snapshot: DerivativesSnapshot,
        scalp_reason: str,
    ) -> str:
        strong_signal = (
            self.config.allow_strong_signal_bypass
            and intent.confidence >= self.config.strong_signal_confidence
        )
        is_long = intent.action == TradeAction.OPEN_LONG
        is_short = intent.action == TradeAction.OPEN_SHORT
        taker_ratio = snapshot.taker_buy_sell_ratio

        if self.config.hard_block_extreme_taker_flow:
            if (
                is_long
                and taker_ratio is not None
                and taker_ratio < self.config.hard_min_taker_buy_sell_ratio_for_long
            ):
                return (
                    "Entry hard-blocked because taker flow is extremely against "
                    f"the long (taker_buy_sell={taker_ratio:.3f})."
                )
            if (
                is_short
                and taker_ratio is not None
                and taker_ratio > self.config.hard_max_taker_buy_sell_ratio_for_short
            ):
                return (
                    "Entry hard-blocked because taker flow is extremely against "
                    f"the short (taker_buy_sell={taker_ratio:.3f})."
                )

        if self.config.block_weak_reversal_entries and not scalp_reason:
            reason = self._weak_reversal_reason(intent, features, snapshot)
            if reason:
                return reason

        if (
            is_long
            and self._crowded_long(snapshot)
            and (self.config.hard_block_crowded_positioning or not strong_signal)
        ):
            return (
                "Entry blocked because derivatives positioning is crowded long "
                f"(funding={_fmt(snapshot.funding_rate)}, "
                f"global_lsr={_fmt(snapshot.global_long_short_ratio)}, "
                f"top_pos={_fmt(snapshot.top_trader_position_ratio)})."
            )

        if (
            is_short
            and self._crowded_short(snapshot)
            and (self.config.hard_block_crowded_positioning or not strong_signal)
        ):
            return (
                "Entry blocked because derivatives positioning is crowded short "
                "and squeeze risk is elevated "
                f"(funding={_fmt(snapshot.funding_rate)}, "
                f"global_lsr={_fmt(snapshot.global_long_short_ratio)}, "
                f"top_pos={_fmt(snapshot.top_trader_position_ratio)})."
            )

        if self.config.require_taker_flow_alignment and not strong_signal:
            if (
                is_long
                and taker_ratio is not None
                and taker_ratio < self.config.min_taker_buy_sell_ratio_for_long
                and not scalp_reason
            ):
                return (
                    "Entry blocked because taker flow is not supporting the long "
                    f"(taker_buy_sell={taker_ratio:.3f})."
                )
            if (
                is_short
                and taker_ratio is not None
                and taker_ratio > self.config.max_taker_buy_sell_ratio_for_short
                and not scalp_reason
            ):
                return (
                    "Entry blocked because taker flow is not supporting the short "
                    f"(taker_buy_sell={taker_ratio:.3f})."
                )

        if (
            self.config.block_trend_on_oi_drop
            and self._trend_like(features)
            and not scalp_reason
        ):
            oi_change = snapshot.open_interest_change_pct
            if (
                oi_change is not None
                and oi_change <= self.config.max_oi_drop_pct_for_trend
            ):
                return (
                    "Entry blocked because price is moving while open interest is "
                    "contracting, which looks more like closeout/liquidation flow "
                    f"than healthy trend (oi_chg={oi_change:.3%})."
                )

        if self._late_breakout(features) and not scalp_reason:
            oi_change = snapshot.open_interest_change_pct
            if (
                oi_change is not None
                and oi_change < self.config.min_oi_rise_pct_for_breakout
            ):
                return (
                    "Entry blocked because breakout lacks open-interest expansion "
                    f"(oi_chg={oi_change:.3%})."
                )

        return ""

    def _high_vol_scalp_reason(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        snapshot: DerivativesSnapshot,
    ) -> str:
        if not self.config.high_vol_scalp_enabled:
            return ""
        if intent.action not in {TradeAction.OPEN_LONG, TradeAction.OPEN_SHORT}:
            return ""
        continuation_reason = self._high_vol_continuation_reason(
            intent,
            features,
            snapshot,
        )
        if continuation_reason:
            return continuation_reason
        if intent.created_by == "high_vol_continuation_candidate":
            return ""
        if intent.confidence < self.config.high_vol_scalp_min_confidence:
            return ""

        direction = 1.0 if intent.action == TradeAction.OPEN_LONG else -1.0
        aligned_return_10 = features.return_10 * direction
        aligned_return_3 = features.return_3 * direction
        if aligned_return_10 < self.config.high_vol_scalp_min_aligned_return_10:
            return ""
        if aligned_return_3 < self.config.high_vol_scalp_min_aligned_return_3:
            return ""
        if features.trend_strength < self.config.high_vol_scalp_min_trend_strength:
            return ""
        if features.whipsaw_score > self.config.high_vol_scalp_max_whipsaw:
            return ""

        taker_ratio = snapshot.taker_buy_sell_ratio
        if intent.action == TradeAction.OPEN_LONG:
            if (
                taker_ratio is not None
                and taker_ratio
                < self.config.high_vol_scalp_min_taker_buy_sell_ratio_for_long
            ):
                return ""
        elif (
            taker_ratio is not None
            and taker_ratio
            > self.config.high_vol_scalp_max_taker_buy_sell_ratio_for_short
        ):
            return ""

        oi_change = snapshot.open_interest_change_pct
        if oi_change is None:
            return ""
        min_oi = self.config.high_vol_scalp_min_abs_oi_change
        if oi_change >= min_oi:
            return (
                "high_vol_scalp=oi_expansion_momentum "
                f"(aligned_return_10={aligned_return_10:.4f}, "
                f"oi_chg={oi_change:.3%}, taker={_fmt(taker_ratio)})"
            )
        if oi_change <= -min_oi:
            if intent.action == TradeAction.OPEN_LONG:
                profile = "short_squeeze_or_closeout_long"
            else:
                profile = "long_capitulation_short"
            return (
                f"high_vol_scalp={profile} "
                f"(aligned_return_10={aligned_return_10:.4f}, "
                f"oi_chg={oi_change:.3%}, taker={_fmt(taker_ratio)})"
            )
        return ""

    def _high_vol_continuation_reason(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        snapshot: DerivativesSnapshot,
    ) -> str:
        if not self.config.high_vol_continuation_enabled:
            return ""
        if intent.confidence < self.config.high_vol_continuation_min_confidence:
            return ""

        direction = 1.0 if intent.action == TradeAction.OPEN_LONG else -1.0
        aligned_return_10 = features.return_10 * direction
        aligned_return_3 = features.return_3 * direction
        if (
            aligned_return_10
            < self.config.high_vol_continuation_min_aligned_return_10
        ):
            return ""
        if aligned_return_3 < self.config.high_vol_continuation_min_aligned_return_3:
            return ""
        if features.trend_strength < self.config.high_vol_continuation_min_trend_strength:
            return ""
        if features.whipsaw_score > self.config.high_vol_continuation_max_whipsaw:
            return ""

        taker_ratio = snapshot.taker_buy_sell_ratio
        if intent.action == TradeAction.OPEN_LONG:
            if (
                taker_ratio is not None
                and taker_ratio
                < self.config.high_vol_continuation_min_taker_buy_sell_ratio_for_long
            ):
                return ""
            profile = "surge_continuation"
        else:
            if (
                taker_ratio is not None
                and taker_ratio
                > self.config.high_vol_continuation_max_taker_buy_sell_ratio_for_short
            ):
                return ""
            profile = "crash_continuation"

        oi_change = snapshot.open_interest_change_pct
        if oi_change is None:
            return ""
        min_oi = self.config.high_vol_continuation_min_abs_oi_change
        if abs(oi_change) < min_oi:
            return ""

        return (
            f"high_vol_scalp={profile} "
            f"(aligned_return_10={aligned_return_10:.4f}, "
            f"aligned_return_3={aligned_return_3:.4f}, "
            f"oi_chg={oi_change:.3%}, taker={_fmt(taker_ratio)})"
        )

    def _apply_high_vol_scalp(
        self,
        intent: TradeIntent,
        scalp_reason: str,
    ) -> TradeIntent:
        stop_loss_pct = intent.stop_loss_pct
        if self.config.high_vol_scalp_max_stop_loss_pct > 0:
            stop_loss_pct = min(
                stop_loss_pct,
                self.config.high_vol_scalp_max_stop_loss_pct,
            )
        take_profit_pct = intent.take_profit_pct
        if self.config.high_vol_scalp_take_profit_pct > 0:
            take_profit_pct = min(
                take_profit_pct,
                self.config.high_vol_scalp_take_profit_pct,
            )
        max_hold_seconds = intent.max_hold_seconds
        if self.config.high_vol_scalp_max_hold_seconds > 0:
            max_hold_seconds = min(
                max_hold_seconds,
                self.config.high_vol_scalp_max_hold_seconds,
            )
        first_take_profit_r = intent.first_take_profit_r
        if self.config.high_vol_scalp_first_take_profit_r > 0:
            first_take_profit_r = _min_positive(
                first_take_profit_r,
                self.config.high_vol_scalp_first_take_profit_r,
            )
        first_take_profit_fraction = max(
            intent.first_take_profit_fraction,
            self.config.high_vol_scalp_first_take_profit_fraction,
        )
        second_take_profit_r = intent.second_take_profit_r
        if self.config.high_vol_scalp_second_take_profit_r > 0:
            second_take_profit_r = _min_positive(
                second_take_profit_r,
                self.config.high_vol_scalp_second_take_profit_r,
            )
        second_take_profit_fraction = max(
            intent.second_take_profit_fraction,
            self.config.high_vol_scalp_second_take_profit_fraction,
        )
        profit_protection_min_favorable_r = intent.profit_protection_min_favorable_r
        if self.config.high_vol_scalp_profit_protection_min_favorable_r > 0:
            profit_protection_min_favorable_r = _min_positive(
                profit_protection_min_favorable_r,
                self.config.high_vol_scalp_profit_protection_min_favorable_r,
            )
        profit_protection_drawdown_r = intent.profit_protection_drawdown_r
        if self.config.high_vol_scalp_profit_protection_drawdown_r > 0:
            profit_protection_drawdown_r = _min_positive(
                profit_protection_drawdown_r,
                self.config.high_vol_scalp_profit_protection_drawdown_r,
            )
        profit_protection_min_current_r = intent.profit_protection_min_current_r
        if self.config.high_vol_scalp_profit_protection_min_current_r > 0:
            profit_protection_min_current_r = _min_positive(
                profit_protection_min_current_r,
                self.config.high_vol_scalp_profit_protection_min_current_r,
            )
        return replace(
            intent,
            risk_fraction=intent.risk_fraction
            * max(0.0, self.config.high_vol_scalp_risk_multiplier),
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            max_hold_seconds=max_hold_seconds,
            breakeven_after_r=(
                self.config.high_vol_scalp_breakeven_after_r
                if self.config.high_vol_scalp_breakeven_after_r > 0
                else intent.breakeven_after_r
            ),
            trailing_after_r=(
                self.config.high_vol_scalp_trailing_after_r
                if self.config.high_vol_scalp_trailing_after_r > 0
                else intent.trailing_after_r
            ),
            trailing_distance_r=(
                self.config.high_vol_scalp_trailing_distance_r
                if self.config.high_vol_scalp_trailing_distance_r > 0
                else intent.trailing_distance_r
            ),
            first_take_profit_r=first_take_profit_r,
            first_take_profit_fraction=first_take_profit_fraction,
            second_take_profit_r=second_take_profit_r,
            second_take_profit_fraction=second_take_profit_fraction,
            profit_protection_min_favorable_r=profit_protection_min_favorable_r,
            profit_protection_drawdown_r=profit_protection_drawdown_r,
            profit_protection_min_current_r=profit_protection_min_current_r,
            created_by="high_vol_scalp",
            reason=(
                f"{intent.reason}; {scalp_reason}; "
                f"scalp_risk_multiplier={self.config.high_vol_scalp_risk_multiplier:.2f}; "
                f"scalp_tp={take_profit_pct:.4f}; scalp_sl={stop_loss_pct:.4f}; "
                f"scalp_hold={max_hold_seconds}s; "
                f"scalp_partials={first_take_profit_r:.2f}R/"
                f"{first_take_profit_fraction:.2f},"
                f"{second_take_profit_r:.2f}R/{second_take_profit_fraction:.2f}; "
                f"scalp_profit_protect={profit_protection_min_favorable_r:.2f}R/"
                f"{profit_protection_drawdown_r:.2f}R/"
                f"{profit_protection_min_current_r:.2f}R"
            ),
        )

    def _weak_reversal_reason(
        self,
        intent: TradeIntent,
        features: FeatureSnapshot,
        snapshot: DerivativesSnapshot,
    ) -> str:
        threshold = self.config.weak_reversal_prior_return_threshold
        oi_change = snapshot.open_interest_change_pct
        taker_ratio = snapshot.taker_buy_sell_ratio

        if intent.action == TradeAction.OPEN_LONG:
            looks_like_reversal = (
                features.return_10 <= -threshold
                or features.range_position <= 0.30
            )
            if not looks_like_reversal:
                return ""
            if (
                features.return_3 > 0
                and (
                    taker_ratio is None
                    or taker_ratio
                    >= self.config.weak_reversal_min_taker_buy_sell_ratio_for_long
                )
                and (
                    oi_change is None
                    or oi_change >= self.config.weak_reversal_min_oi_change_pct
                )
            ):
                return ""
            return (
                "Entry blocked because this looks like a weak long reversal: "
                f"return_10={features.return_10:.4f}, "
                f"return_3={features.return_3:.4f}, "
                f"range_position={features.range_position:.3f}, "
                f"taker_buy_sell={_fmt(taker_ratio)}, "
                f"oi_chg={_fmt(oi_change)}."
            )

        if intent.action == TradeAction.OPEN_SHORT:
            looks_like_reversal = (
                features.return_10 >= threshold
                or features.range_position >= 0.70
            )
            if not looks_like_reversal:
                return ""
            if (
                features.return_3 < 0
                and (
                    taker_ratio is None
                    or taker_ratio
                    <= self.config.weak_reversal_max_taker_buy_sell_ratio_for_short
                )
                and (
                    oi_change is None
                    or oi_change >= self.config.weak_reversal_min_oi_change_pct
                )
            ):
                return ""
            return (
                "Entry blocked because this looks like a weak short reversal: "
                f"return_10={features.return_10:.4f}, "
                f"return_3={features.return_3:.4f}, "
                f"range_position={features.range_position:.3f}, "
                f"taker_buy_sell={_fmt(taker_ratio)}, "
                f"oi_chg={_fmt(oi_change)}."
            )

        return ""

    def _crowded_long(self, snapshot: DerivativesSnapshot) -> bool:
        funding_hot = (
            snapshot.funding_rate is not None
            and snapshot.funding_rate > self.config.max_abs_funding_rate
        )
        ratio_hot = any(
            ratio is not None and ratio > self.config.max_crowded_long_ratio
            for ratio in [
                snapshot.global_long_short_ratio,
                snapshot.top_trader_account_ratio,
                snapshot.top_trader_position_ratio,
            ]
        )
        return funding_hot and ratio_hot

    def _crowded_short(self, snapshot: DerivativesSnapshot) -> bool:
        funding_cold = (
            snapshot.funding_rate is not None
            and snapshot.funding_rate < -self.config.max_abs_funding_rate
        )
        ratio_cold = any(
            ratio is not None and ratio < self.config.min_crowded_short_ratio
            for ratio in [
                snapshot.global_long_short_ratio,
                snapshot.top_trader_account_ratio,
                snapshot.top_trader_position_ratio,
            ]
        )
        return funding_cold and ratio_cold

    def _trend_like(self, features: FeatureSnapshot) -> bool:
        return features.market_regime == "trend" or features.trend_strength >= 0.70

    def _late_breakout(self, features: FeatureSnapshot) -> bool:
        return (
            features.range_position >= 0.90
            and features.return_10 > 0
        ) or (
            features.range_position <= 0.10
            and features.return_10 < 0
        )

    def _hold(self, intent: TradeIntent, reason: str) -> TradeIntent:
        return replace(intent, action=TradeAction.HOLD, reason=reason)


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6f}"


def _min_positive(current: float, candidate: float) -> float:
    if current <= 0:
        return candidate
    return min(current, candidate)
