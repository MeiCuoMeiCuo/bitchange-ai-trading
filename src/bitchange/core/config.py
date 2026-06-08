from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.9/3.10
    tomllib = None  # type: ignore[assignment]

from bitchange.core.types import RiskConfig


@dataclass(frozen=True)
class StrategyConfig:
    min_edge: float = 0.001
    min_signal_confidence: float = 0.50
    min_trend_strength: float = 0.0
    min_trend_return: float = 0.0
    min_trend_quality: float = 0.0
    max_whipsaw_score: float = 0.0
    max_entry_spread_pct: float = 0.0
    min_take_profit_pct: float = 0.0
    max_take_profit_pct: float = 0.0
    opportunity_scoring_enabled: bool = False
    min_opportunity_score: float = 0.0
    tier_a_opportunity_score: float = 80.0
    tier_b_opportunity_score: float = 72.0
    tier_c_opportunity_score: float = 64.0
    tier_a_max_correlated_accounts: int = 3
    tier_b_max_correlated_accounts: int = 2
    tier_c_max_correlated_accounts: int = 1
    tier_a_risk_multiplier: float = 1.0
    tier_b_risk_multiplier: float = 0.75
    tier_c_risk_multiplier: float = 0.50
    opportunity_quality_override_min_score: float = 0.0
    opportunity_quality_override_tolerance: float = 0.0
    max_entries_per_run: int = 0
    max_entries_per_symbol: int = 0
    max_correlated_symbol_side_accounts: int = 0
    active_variant_names: list[str] = field(default_factory=list)
    block_opposite_symbol_side_entries: bool = False
    opposite_symbol_side_min_score: float = 0.0
    opposite_symbol_side_min_loss_to_flip: float = 0.0
    opposite_symbol_side_max_accounts: int = 0
    entry_cooldown_seconds: int = 0
    max_opposing_order_book_imbalance: float = 0.0
    max_chase_range_position: float = 0.0
    max_chase_return_10: float = 0.0
    short_clean_trend_min_score: float = 0.0
    short_clean_trend_quality: float = 0.0
    high_vol_regime_min_symbol_volatility: float = 0.0
    high_vol_regime_bypass_score: float = 0.0
    max_entry_ewma_volatility: float = 0.0
    exhaustion_guard_enabled: bool = False
    exhaustion_return_10: float = 0.08
    exhaustion_rebound_return_1: float = 0.003
    exhaustion_range_edge: float = 0.25
    exhaustion_min_volatility: float = 0.012
    edge_reversal_guard_enabled: bool = False
    edge_reversal_return_10: float = 0.018
    edge_reversal_opposite_return_1: float = 0.002
    edge_reversal_range_edge: float = 0.82
    edge_reversal_min_volatility: float = 0.0025
    edge_reversal_bypass_score: float = 92.0
    edge_reversal_risk_multiplier: float = 0.35
    target_reward_risk: float = 1.8
    strong_trend_min_strength: float = 0.70
    strong_trend_reward_risk: float = 0.0
    strong_trend_max_hold_seconds: int = 0
    strong_trend_breakeven_after_r: float = 0.0
    strong_trend_trailing_after_r: float = 0.0
    strong_trend_trailing_distance_r: float = 0.0
    volatility_stop_multiplier: float = 2.2
    min_stop_loss_pct: float = 0.003
    max_stop_loss_pct: float = 0.025
    breakeven_after_r: float = 0.0
    breakeven_buffer_pct: float = 0.0
    trailing_after_r: float = 0.0
    trailing_distance_r: float = 1.0
    exit_if_no_profit_after_seconds: int = 0
    no_profit_buffer_pct: float = 0.0
    progress_check_seconds: int = 0
    min_progress_r: float = 0.0
    first_take_profit_r: float = 0.0
    first_take_profit_fraction: float = 0.0
    second_take_profit_r: float = 0.0
    second_take_profit_fraction: float = 0.0
    profit_protection_enabled: bool = False
    profit_protection_min_favorable_r: float = 0.0
    profit_protection_drawdown_r: float = 0.0
    profit_protection_min_current_r: float = 0.0
    stop_loss_cooldown_seconds: int = 0
    max_consecutive_symbol_losses: int = 0
    symbol_loss_cooldown_seconds: int = 0
    symbol_session_loss_limit: float = 0.0
    reverse_after_loss_cooldown_seconds: int = 0
    reverse_after_loss_confidence_boost: float = 0.0
    reverse_after_loss_min_trend_strength: float = 0.0
    loss_risk_scale_per_loss: float = 1.0
    min_loss_risk_multiplier: float = 1.0
    loss_risk_recovery_seconds: int = 0
    entry_cutoff_before_end_seconds: int = 0
    default_max_hold_seconds: int = 1800
    dynamic_parameters_enabled: bool = False
    fee_aware_min_reward_to_cost: float = 0.0
    dynamic_min_score_base: float = 0.0
    dynamic_chop_score_add: float = 0.0
    dynamic_low_quality_score_add: float = 0.0
    dynamic_high_volatility_threshold: float = 0.0
    dynamic_extreme_volatility_threshold: float = 0.0
    dynamic_high_volatility_score_add: float = 0.0
    dynamic_extreme_volatility_score_add: float = 0.0
    dynamic_high_volatility_risk_multiplier: float = 1.0
    dynamic_extreme_volatility_risk_multiplier: float = 1.0
    dynamic_trend_hold_multiplier: float = 1.0
    dynamic_trend_reward_multiplier: float = 1.0
    dynamic_max_hold_seconds: int = 0
    account_drawdown_soft_pct: float = 0.0
    account_drawdown_hard_pct: float = 0.0
    account_drawdown_min_risk_multiplier: float = 0.0
    account_drawdown_score_add: float = 0.0
    rolling_symbol_quality_enabled: bool = False
    symbol_quality_min_trades: int = 0
    symbol_quality_lookback_trades: int = 0
    symbol_quality_min_net_pnl: float = 0.0
    symbol_quality_min_win_rate: float = 0.0
    symbol_quality_cooldown_seconds: int = 0
    market_psychology_enabled: bool = False
    psychology_block_danger_score: float = 0.72
    psychology_reduce_danger_score: float = 0.45
    psychology_min_risk_multiplier: float = 0.35
    psychology_late_move_return_10: float = 0.014
    psychology_extreme_move_return_10: float = 0.030
    psychology_range_edge: float = 0.88
    psychology_wick_reversal_ratio: float = 0.42
    psychology_volume_spike_multiplier: float = 2.20
    psychology_chop_whipsaw: float = 0.62
    psychology_min_clean_trend_quality: float = 0.52
    psychology_market_against_weight: float = 0.18
    psychology_stop_hunt_lookback: int = 20
    psychology_strong_signal_score: float = 88.0
    market_event_filter_enabled: bool = False
    event_block_trap_score: float = 0.70
    event_reduce_trap_score: float = 0.45
    event_min_confirmation_score: float = 0.55
    event_min_risk_multiplier: float = 0.35
    event_late_move_return_10: float = 0.018
    event_extreme_move_return_10: float = 0.035
    event_orderbook_opposition: float = 0.25
    event_min_oi_change_for_continuation: float = 0.0015
    event_taker_pressure_threshold: float = 0.04
    event_liquidation_pressure_threshold: float = 0.25
    event_strong_signal_score: float = 90.0
    event_strong_confirmation_score: float = 0.72
    coin_type_routing_enabled: bool = False
    coin_type_disabled_types: list[str] = field(default_factory=list)
    coin_type_strong_signal_score: float = 90.0
    coin_type_meme_score_add: float = 5.0
    coin_type_liquidation_score_add: float = 3.0
    coin_type_large_alt_short_score_add: float = 0.0
    coin_type_chop_score_add: float = 10.0
    coin_type_thin_liquidity_score_add: float = 14.0
    coin_type_new_listing_score_add: float = 12.0
    coin_type_major_risk_multiplier: float = 0.75
    coin_type_large_alt_risk_multiplier: float = 0.85
    coin_type_meme_risk_multiplier: float = 0.62
    coin_type_liquidation_risk_multiplier: float = 0.78
    coin_type_trend_high_vol_risk_multiplier: float = 1.05
    coin_type_chop_risk_multiplier: float = 0.30
    coin_type_thin_liquidity_risk_multiplier: float = 0.18
    coin_type_max_spread_for_thin_liquidity: float = 0.0025
    coin_type_meme_late_chase_return: float = 0.026
    coin_type_liquidation_strong_score: float = 94.0
    coin_type_liquidation_min_aligned_return_3: float = 0.004
    coin_type_liquidation_min_trend_quality: float = 0.62
    coin_type_liquidation_max_whipsaw: float = 0.40
    coin_type_liquidation_min_taker_pressure: float = 0.04
    coin_type_liquidation_min_oi_change: float = 0.004
    market_regime_guard_enabled: bool = False
    regime_guard_lookback_bars: int = 12
    regime_defensive_score: float = 0.52
    regime_block_score: float = 0.78
    regime_min_risk_multiplier: float = 0.30
    regime_score_add: float = 6.0
    regime_strong_signal_score: float = 90.0
    regime_trap_ratio_threshold: float = 0.35
    regime_chop_efficiency_threshold: float = 0.16
    regime_hard_block_direction_enabled: bool = False
    regime_direction_block_min_breadth: float = 0.10
    regime_major_trend_block_long_below: float = -0.003
    regime_major_trend_block_short_above: float = 0.003
    variant_allocator_enabled: bool = False
    variant_allocator_min_trades: int = 4
    variant_allocator_lookback_trades: int = 12
    variant_allocator_min_net_pnl: float = -8.0
    variant_allocator_min_win_rate: float = 0.35
    variant_allocator_min_risk_multiplier: float = 0.35
    variant_allocator_block_loss_streak: int = 4
    variant_allocator_strong_signal_score: float = 88.0
    portfolio_symbol_side_quality_enabled: bool = False
    portfolio_symbol_side_quality_min_trades: int = 0
    portfolio_symbol_side_quality_lookback_trades: int = 0
    portfolio_symbol_side_quality_min_net_pnl: float = 0.0
    portfolio_symbol_side_quality_min_win_rate: float = 0.0
    portfolio_symbol_side_quality_bypass_score: float = 0.0
    portfolio_symbol_profit_lock_enabled: bool = False
    portfolio_symbol_profit_lock_net_pnl: float = 0.0
    portfolio_symbol_profit_lock_bypass_score: float = 0.0
    meta_model_enabled: bool = False
    meta_model_path: str = ""
    meta_model_min_prob: float = 0.0
    meta_model_risk_scale_min: float = 0.0
    high_vol_scalp_enabled: bool = False
    high_vol_scalp_min_opportunity_score: float = 70.0
    high_vol_scalp_coin_type_min_score: float = 76.0
    high_vol_scalp_min_aligned_return_10: float = 0.014
    high_vol_scalp_min_aligned_return_3: float = -0.002
    high_vol_scalp_min_trend_strength: float = 0.70
    high_vol_scalp_max_whipsaw: float = 0.68
    high_vol_scalp_max_entry_ewma_volatility: float = 0.0
    high_vol_continuation_enabled: bool = False
    high_vol_continuation_min_direction_prob: float = 0.80
    high_vol_continuation_min_confidence: float = 0.42
    high_vol_continuation_min_edge: float = 0.0010
    high_vol_continuation_min_aligned_return_10: float = 0.006
    high_vol_continuation_min_aligned_return_3: float = -0.006
    high_vol_continuation_min_trend_strength: float = 0.30
    high_vol_continuation_max_whipsaw: float = 0.90
    high_vol_continuation_min_volatility: float = 0.002


@dataclass(frozen=True)
class SimulationConfig:
    steps: int = 250
    interval_seconds: int = 30
    warmup_steps: int = 0
    close_open_positions_on_end: bool = False
    seed: int = 42
    initial_prices: dict[str, float] = field(default_factory=dict)
    fee_rate: float = 0.0004
    slippage_rate: float = 0.0


@dataclass(frozen=True)
class ExecutionConfig:
    taker_slippage_bps: float = 5.0
    maker_slippage_bps: float = 1.0
    stop_gap_bps: float = 8.0


@dataclass(frozen=True)
class UniverseConfig:
    enabled: bool = False
    source_exchange: str = "BINANCE"
    quote_asset: str = "USDT"
    top_n: int = 5
    candidate_pool_size: int = 20
    min_quote_volume: float = 50_000_000.0
    min_data_sources: int = 2
    exclude_symbols: list[str] = field(default_factory=list)
    selection_quality_gate_enabled: bool = False
    selection_min_avg_score: float = 0.0
    selection_min_avg_return_pct: float = 0.0
    selection_min_positive_return_count: int = 0
    selection_max_top_trend_efficiency: float = 0.0
    selection_no_trade_guard_enabled: bool = False
    selection_variant_routing_enabled: bool = False
    selection_variant_complementary_names: list[str] = field(default_factory=list)
    selection_variant_breakout_names: list[str] = field(default_factory=list)
    selection_variant_pullback_names: list[str] = field(default_factory=list)
    selection_variant_high_edge_names: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SentimentConfig:
    enabled: bool = False
    period: str = "5m"
    limit: int = 1
    refresh_seconds: int = 60
    require_data: bool = True
    min_alignment_score: float = 0.12
    strong_signal_confidence: float = 0.78
    max_abs_funding_rate: float = 0.0015
    max_crowded_long_account: float = 0.70
    min_crowded_short_account: float = 0.30
    block_short_symbol_momentum_above: float = 1.0
    block_long_symbol_momentum_below: float = -1.0
    block_short_major_market_above: float = 1.0
    block_long_major_market_below: float = -1.0


@dataclass(frozen=True)
class DerivativesConfig:
    enabled: bool = False
    period: str = "5m"
    limit: int = 30
    refresh_seconds: int = 300
    history_enabled: bool = False
    history_provider: str = "auto"
    history_cache_dir: str = "runs/cache/derivatives"
    history_max_staleness_seconds: int = 900
    coinalyze_api_key_env: str = "COINALYZE_API_KEY"
    require_data: bool = False
    strong_signal_confidence: float = 0.78
    allow_strong_signal_bypass: bool = True
    max_abs_funding_rate: float = 0.0025
    max_crowded_long_ratio: float = 2.50
    min_crowded_short_ratio: float = 0.45
    hard_block_crowded_positioning: bool = False
    require_taker_flow_alignment: bool = True
    min_taker_buy_sell_ratio_for_long: float = 1.02
    max_taker_buy_sell_ratio_for_short: float = 0.98
    hard_block_extreme_taker_flow: bool = False
    hard_min_taker_buy_sell_ratio_for_long: float = 0.90
    hard_max_taker_buy_sell_ratio_for_short: float = 1.20
    block_trend_on_oi_drop: bool = True
    max_oi_drop_pct_for_trend: float = -0.03
    min_oi_rise_pct_for_breakout: float = 0.0
    block_weak_reversal_entries: bool = False
    weak_reversal_prior_return_threshold: float = 0.006
    weak_reversal_min_taker_buy_sell_ratio_for_long: float = 1.08
    weak_reversal_max_taker_buy_sell_ratio_for_short: float = 0.92
    weak_reversal_min_oi_change_pct: float = 0.004
    high_vol_scalp_enabled: bool = False
    high_vol_scalp_min_confidence: float = 0.78
    high_vol_scalp_min_aligned_return_10: float = 0.014
    high_vol_scalp_min_aligned_return_3: float = -0.002
    high_vol_scalp_min_trend_strength: float = 0.70
    high_vol_scalp_max_whipsaw: float = 0.68
    high_vol_scalp_min_abs_oi_change: float = 0.008
    high_vol_scalp_min_taker_buy_sell_ratio_for_long: float = 0.65
    high_vol_scalp_max_taker_buy_sell_ratio_for_short: float = 1.55
    high_vol_scalp_risk_multiplier: float = 0.45
    high_vol_scalp_max_stop_loss_pct: float = 0.026
    high_vol_scalp_take_profit_pct: float = 0.055
    high_vol_scalp_max_hold_seconds: int = 1800
    high_vol_scalp_breakeven_after_r: float = 0.9
    high_vol_scalp_trailing_after_r: float = 1.5
    high_vol_scalp_trailing_distance_r: float = 0.9
    high_vol_scalp_first_take_profit_r: float = 0.0
    high_vol_scalp_first_take_profit_fraction: float = 0.0
    high_vol_scalp_second_take_profit_r: float = 0.0
    high_vol_scalp_second_take_profit_fraction: float = 0.0
    high_vol_scalp_profit_protection_min_favorable_r: float = 0.0
    high_vol_scalp_profit_protection_drawdown_r: float = 0.0
    high_vol_scalp_profit_protection_min_current_r: float = 0.0
    high_vol_continuation_enabled: bool = False
    high_vol_continuation_min_confidence: float = 0.42
    high_vol_continuation_min_aligned_return_10: float = 0.006
    high_vol_continuation_min_aligned_return_3: float = -0.006
    high_vol_continuation_min_trend_strength: float = 0.30
    high_vol_continuation_max_whipsaw: float = 0.90
    high_vol_continuation_min_abs_oi_change: float = 0.004
    high_vol_continuation_min_taker_buy_sell_ratio_for_long: float = 0.92
    high_vol_continuation_max_taker_buy_sell_ratio_for_short: float = 1.08


@dataclass(frozen=True)
class AppConfig:
    mode: str
    starting_equity: float
    base_exchange: str
    symbols: list[str]
    data_exchanges: list[str]
    risk: RiskConfig
    strategy: StrategyConfig
    simulation: SimulationConfig
    execution: ExecutionConfig
    universe: UniverseConfig
    sentiment: SentimentConfig
    derivatives: DerivativesConfig


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    raw = _load_toml(config_path)

    risk_raw = raw.get("risk", {})
    strategy_raw = raw.get("strategy", {})
    simulation_raw = raw.get("simulation", {})
    execution_raw = raw.get("execution", {})
    universe_raw = raw.get("universe", {})
    sentiment_raw = raw.get("sentiment", {})
    derivatives_raw = raw.get("derivatives", {})

    return AppConfig(
        mode=str(raw.get("mode", "paper")),
        starting_equity=float(raw.get("starting_equity", 10000.0)),
        base_exchange=str(raw.get("base_exchange", "BINANCE")),
        symbols=list(raw.get("symbols", [])),
        data_exchanges=list(raw.get("data_exchanges", ["BINANCE"])),
        risk=RiskConfig(
            max_leverage=int(risk_raw.get("max_leverage", 5)),
            max_risk_per_trade_fraction=float(
                risk_raw.get("max_risk_per_trade_fraction", 0.005)
            ),
            use_kelly=bool(risk_raw.get("use_kelly", True)),
            kelly_fraction=float(risk_raw.get("kelly_fraction", 0.25)),
            max_kelly_risk_per_trade=float(
                risk_raw.get("max_kelly_risk_per_trade", 0.015)
            ),
            max_correlated_notional_fraction=float(
                risk_raw.get("max_correlated_notional_fraction", 0.5)
            ),
            max_consecutive_losses=int(risk_raw.get("max_consecutive_losses", 4)),
            cooldown_after_losses_seconds=int(
                risk_raw.get("cooldown_after_losses_seconds", 14400)
            ),
            max_margin_fraction_per_trade=float(
                risk_raw.get("max_margin_fraction_per_trade", 0.20)
            ),
            min_margin_usdt_per_trade=float(
                risk_raw.get("min_margin_usdt_per_trade", 0.0)
            ),
            min_margin_fraction_per_trade=float(
                risk_raw.get("min_margin_fraction_per_trade", 0.0)
            ),
            min_margin_opportunity_score=float(
                risk_raw.get("min_margin_opportunity_score", 0.0)
            ),
            max_total_margin_fraction=float(
                risk_raw.get("max_total_margin_fraction", 0.50)
            ),
            max_daily_loss_fraction=float(risk_raw.get("max_daily_loss_fraction", 0.02)),
            min_confidence=float(risk_raw.get("min_confidence", 0.55)),
            max_slippage_pct=float(risk_raw.get("max_slippage_pct", 0.0015)),
            allow_short=bool(risk_raw.get("allow_short", True)),
            allow_pyramiding=bool(risk_raw.get("allow_pyramiding", False)),
        ),
        strategy=StrategyConfig(
            min_edge=float(strategy_raw.get("min_edge", 0.001)),
            min_signal_confidence=float(
                strategy_raw.get("min_signal_confidence", 0.50)
            ),
            min_trend_strength=float(strategy_raw.get("min_trend_strength", 0.0)),
            min_trend_return=float(strategy_raw.get("min_trend_return", 0.0)),
            min_trend_quality=float(strategy_raw.get("min_trend_quality", 0.0)),
            max_whipsaw_score=float(strategy_raw.get("max_whipsaw_score", 0.0)),
            max_entry_spread_pct=float(strategy_raw.get("max_entry_spread_pct", 0.0)),
            min_take_profit_pct=float(strategy_raw.get("min_take_profit_pct", 0.0)),
            max_take_profit_pct=float(strategy_raw.get("max_take_profit_pct", 0.0)),
            opportunity_scoring_enabled=bool(
                strategy_raw.get("opportunity_scoring_enabled", False)
            ),
            min_opportunity_score=float(strategy_raw.get("min_opportunity_score", 0.0)),
            tier_a_opportunity_score=float(
                strategy_raw.get("tier_a_opportunity_score", 80.0)
            ),
            tier_b_opportunity_score=float(
                strategy_raw.get("tier_b_opportunity_score", 72.0)
            ),
            tier_c_opportunity_score=float(
                strategy_raw.get("tier_c_opportunity_score", 64.0)
            ),
            tier_a_max_correlated_accounts=int(
                strategy_raw.get("tier_a_max_correlated_accounts", 3)
            ),
            tier_b_max_correlated_accounts=int(
                strategy_raw.get("tier_b_max_correlated_accounts", 2)
            ),
            tier_c_max_correlated_accounts=int(
                strategy_raw.get("tier_c_max_correlated_accounts", 1)
            ),
            tier_a_risk_multiplier=float(
                strategy_raw.get("tier_a_risk_multiplier", 1.0)
            ),
            tier_b_risk_multiplier=float(
                strategy_raw.get("tier_b_risk_multiplier", 0.75)
            ),
            tier_c_risk_multiplier=float(
                strategy_raw.get("tier_c_risk_multiplier", 0.50)
            ),
            opportunity_quality_override_min_score=float(
                strategy_raw.get("opportunity_quality_override_min_score", 0.0)
            ),
            opportunity_quality_override_tolerance=float(
                strategy_raw.get("opportunity_quality_override_tolerance", 0.0)
            ),
            max_entries_per_run=int(strategy_raw.get("max_entries_per_run", 0)),
            max_entries_per_symbol=int(
                strategy_raw.get("max_entries_per_symbol", 0)
            ),
            max_correlated_symbol_side_accounts=int(
                strategy_raw.get("max_correlated_symbol_side_accounts", 0)
            ),
            active_variant_names=[
                str(name)
                for name in strategy_raw.get("active_variant_names", [])
            ],
            block_opposite_symbol_side_entries=bool(
                strategy_raw.get("block_opposite_symbol_side_entries", False)
            ),
            opposite_symbol_side_min_score=float(
                strategy_raw.get("opposite_symbol_side_min_score", 0.0)
            ),
            opposite_symbol_side_min_loss_to_flip=float(
                strategy_raw.get("opposite_symbol_side_min_loss_to_flip", 0.0)
            ),
            opposite_symbol_side_max_accounts=int(
                strategy_raw.get("opposite_symbol_side_max_accounts", 0)
            ),
            entry_cooldown_seconds=int(
                strategy_raw.get("entry_cooldown_seconds", 0)
            ),
            max_opposing_order_book_imbalance=float(
                strategy_raw.get("max_opposing_order_book_imbalance", 0.0)
            ),
            max_chase_range_position=float(
                strategy_raw.get("max_chase_range_position", 0.0)
            ),
            max_chase_return_10=float(strategy_raw.get("max_chase_return_10", 0.0)),
            short_clean_trend_min_score=float(
                strategy_raw.get("short_clean_trend_min_score", 0.0)
            ),
            short_clean_trend_quality=float(
                strategy_raw.get("short_clean_trend_quality", 0.0)
            ),
            high_vol_regime_min_symbol_volatility=float(
                strategy_raw.get("high_vol_regime_min_symbol_volatility", 0.0)
            ),
            high_vol_regime_bypass_score=float(
                strategy_raw.get("high_vol_regime_bypass_score", 0.0)
            ),
            max_entry_ewma_volatility=float(
                strategy_raw.get("max_entry_ewma_volatility", 0.0)
            ),
            exhaustion_guard_enabled=bool(
                strategy_raw.get("exhaustion_guard_enabled", False)
            ),
            exhaustion_return_10=float(
                strategy_raw.get("exhaustion_return_10", 0.08)
            ),
            exhaustion_rebound_return_1=float(
                strategy_raw.get("exhaustion_rebound_return_1", 0.003)
            ),
            exhaustion_range_edge=float(
                strategy_raw.get("exhaustion_range_edge", 0.25)
            ),
            exhaustion_min_volatility=float(
                strategy_raw.get("exhaustion_min_volatility", 0.012)
            ),
            edge_reversal_guard_enabled=bool(
                strategy_raw.get("edge_reversal_guard_enabled", False)
            ),
            edge_reversal_return_10=float(
                strategy_raw.get("edge_reversal_return_10", 0.018)
            ),
            edge_reversal_opposite_return_1=float(
                strategy_raw.get("edge_reversal_opposite_return_1", 0.002)
            ),
            edge_reversal_range_edge=float(
                strategy_raw.get("edge_reversal_range_edge", 0.82)
            ),
            edge_reversal_min_volatility=float(
                strategy_raw.get("edge_reversal_min_volatility", 0.0025)
            ),
            edge_reversal_bypass_score=float(
                strategy_raw.get("edge_reversal_bypass_score", 92.0)
            ),
            edge_reversal_risk_multiplier=float(
                strategy_raw.get("edge_reversal_risk_multiplier", 0.35)
            ),
            target_reward_risk=float(strategy_raw.get("target_reward_risk", 1.8)),
            strong_trend_min_strength=float(
                strategy_raw.get("strong_trend_min_strength", 0.70)
            ),
            strong_trend_reward_risk=float(
                strategy_raw.get("strong_trend_reward_risk", 0.0)
            ),
            strong_trend_max_hold_seconds=int(
                strategy_raw.get("strong_trend_max_hold_seconds", 0)
            ),
            strong_trend_breakeven_after_r=float(
                strategy_raw.get("strong_trend_breakeven_after_r", 0.0)
            ),
            strong_trend_trailing_after_r=float(
                strategy_raw.get("strong_trend_trailing_after_r", 0.0)
            ),
            strong_trend_trailing_distance_r=float(
                strategy_raw.get("strong_trend_trailing_distance_r", 0.0)
            ),
            volatility_stop_multiplier=float(
                strategy_raw.get("volatility_stop_multiplier", 2.2)
            ),
            min_stop_loss_pct=float(strategy_raw.get("min_stop_loss_pct", 0.003)),
            max_stop_loss_pct=float(strategy_raw.get("max_stop_loss_pct", 0.025)),
            breakeven_after_r=float(strategy_raw.get("breakeven_after_r", 0.0)),
            breakeven_buffer_pct=float(
                strategy_raw.get("breakeven_buffer_pct", 0.0)
            ),
            trailing_after_r=float(strategy_raw.get("trailing_after_r", 0.0)),
            trailing_distance_r=float(strategy_raw.get("trailing_distance_r", 1.0)),
            exit_if_no_profit_after_seconds=int(
                strategy_raw.get("exit_if_no_profit_after_seconds", 0)
            ),
            no_profit_buffer_pct=float(strategy_raw.get("no_profit_buffer_pct", 0.0)),
            progress_check_seconds=int(strategy_raw.get("progress_check_seconds", 0)),
            min_progress_r=float(strategy_raw.get("min_progress_r", 0.0)),
            first_take_profit_r=float(strategy_raw.get("first_take_profit_r", 0.0)),
            first_take_profit_fraction=float(
                strategy_raw.get("first_take_profit_fraction", 0.0)
            ),
            second_take_profit_r=float(strategy_raw.get("second_take_profit_r", 0.0)),
            second_take_profit_fraction=float(
                strategy_raw.get("second_take_profit_fraction", 0.0)
            ),
            profit_protection_enabled=bool(
                strategy_raw.get("profit_protection_enabled", False)
            ),
            profit_protection_min_favorable_r=float(
                strategy_raw.get("profit_protection_min_favorable_r", 0.0)
            ),
            profit_protection_drawdown_r=float(
                strategy_raw.get("profit_protection_drawdown_r", 0.0)
            ),
            profit_protection_min_current_r=float(
                strategy_raw.get("profit_protection_min_current_r", 0.0)
            ),
            stop_loss_cooldown_seconds=int(
                strategy_raw.get("stop_loss_cooldown_seconds", 0)
            ),
            max_consecutive_symbol_losses=int(
                strategy_raw.get("max_consecutive_symbol_losses", 0)
            ),
            symbol_loss_cooldown_seconds=int(
                strategy_raw.get("symbol_loss_cooldown_seconds", 0)
            ),
            symbol_session_loss_limit=float(
                strategy_raw.get("symbol_session_loss_limit", 0.0)
            ),
            reverse_after_loss_cooldown_seconds=int(
                strategy_raw.get("reverse_after_loss_cooldown_seconds", 0)
            ),
            reverse_after_loss_confidence_boost=float(
                strategy_raw.get("reverse_after_loss_confidence_boost", 0.0)
            ),
            reverse_after_loss_min_trend_strength=float(
                strategy_raw.get("reverse_after_loss_min_trend_strength", 0.0)
            ),
            loss_risk_scale_per_loss=float(
                strategy_raw.get("loss_risk_scale_per_loss", 1.0)
            ),
            min_loss_risk_multiplier=float(
                strategy_raw.get("min_loss_risk_multiplier", 1.0)
            ),
            loss_risk_recovery_seconds=int(
                strategy_raw.get("loss_risk_recovery_seconds", 0)
            ),
            entry_cutoff_before_end_seconds=int(
                strategy_raw.get("entry_cutoff_before_end_seconds", 0)
            ),
            default_max_hold_seconds=int(
                strategy_raw.get("default_max_hold_seconds", 1800)
            ),
            dynamic_parameters_enabled=bool(
                strategy_raw.get("dynamic_parameters_enabled", False)
            ),
            fee_aware_min_reward_to_cost=float(
                strategy_raw.get("fee_aware_min_reward_to_cost", 0.0)
            ),
            dynamic_min_score_base=float(
                strategy_raw.get("dynamic_min_score_base", 0.0)
            ),
            dynamic_chop_score_add=float(
                strategy_raw.get("dynamic_chop_score_add", 0.0)
            ),
            dynamic_low_quality_score_add=float(
                strategy_raw.get("dynamic_low_quality_score_add", 0.0)
            ),
            dynamic_high_volatility_threshold=float(
                strategy_raw.get("dynamic_high_volatility_threshold", 0.0)
            ),
            dynamic_extreme_volatility_threshold=float(
                strategy_raw.get("dynamic_extreme_volatility_threshold", 0.0)
            ),
            dynamic_high_volatility_score_add=float(
                strategy_raw.get("dynamic_high_volatility_score_add", 0.0)
            ),
            dynamic_extreme_volatility_score_add=float(
                strategy_raw.get("dynamic_extreme_volatility_score_add", 0.0)
            ),
            dynamic_high_volatility_risk_multiplier=float(
                strategy_raw.get("dynamic_high_volatility_risk_multiplier", 1.0)
            ),
            dynamic_extreme_volatility_risk_multiplier=float(
                strategy_raw.get("dynamic_extreme_volatility_risk_multiplier", 1.0)
            ),
            dynamic_trend_hold_multiplier=float(
                strategy_raw.get("dynamic_trend_hold_multiplier", 1.0)
            ),
            dynamic_trend_reward_multiplier=float(
                strategy_raw.get("dynamic_trend_reward_multiplier", 1.0)
            ),
            dynamic_max_hold_seconds=int(
                strategy_raw.get("dynamic_max_hold_seconds", 0)
            ),
            account_drawdown_soft_pct=float(
                strategy_raw.get("account_drawdown_soft_pct", 0.0)
            ),
            account_drawdown_hard_pct=float(
                strategy_raw.get("account_drawdown_hard_pct", 0.0)
            ),
            account_drawdown_min_risk_multiplier=float(
                strategy_raw.get("account_drawdown_min_risk_multiplier", 0.0)
            ),
            account_drawdown_score_add=float(
                strategy_raw.get("account_drawdown_score_add", 0.0)
            ),
            rolling_symbol_quality_enabled=bool(
                strategy_raw.get("rolling_symbol_quality_enabled", False)
            ),
            symbol_quality_min_trades=int(
                strategy_raw.get("symbol_quality_min_trades", 0)
            ),
            symbol_quality_lookback_trades=int(
                strategy_raw.get("symbol_quality_lookback_trades", 0)
            ),
            symbol_quality_min_net_pnl=float(
                strategy_raw.get("symbol_quality_min_net_pnl", 0.0)
            ),
            symbol_quality_min_win_rate=float(
                strategy_raw.get("symbol_quality_min_win_rate", 0.0)
            ),
            symbol_quality_cooldown_seconds=int(
                strategy_raw.get("symbol_quality_cooldown_seconds", 0)
            ),
            market_psychology_enabled=bool(
                strategy_raw.get("market_psychology_enabled", False)
            ),
            psychology_block_danger_score=float(
                strategy_raw.get("psychology_block_danger_score", 0.72)
            ),
            psychology_reduce_danger_score=float(
                strategy_raw.get("psychology_reduce_danger_score", 0.45)
            ),
            psychology_min_risk_multiplier=float(
                strategy_raw.get("psychology_min_risk_multiplier", 0.35)
            ),
            psychology_late_move_return_10=float(
                strategy_raw.get("psychology_late_move_return_10", 0.014)
            ),
            psychology_extreme_move_return_10=float(
                strategy_raw.get("psychology_extreme_move_return_10", 0.030)
            ),
            psychology_range_edge=float(
                strategy_raw.get("psychology_range_edge", 0.88)
            ),
            psychology_wick_reversal_ratio=float(
                strategy_raw.get("psychology_wick_reversal_ratio", 0.42)
            ),
            psychology_volume_spike_multiplier=float(
                strategy_raw.get("psychology_volume_spike_multiplier", 2.20)
            ),
            psychology_chop_whipsaw=float(
                strategy_raw.get("psychology_chop_whipsaw", 0.62)
            ),
            psychology_min_clean_trend_quality=float(
                strategy_raw.get("psychology_min_clean_trend_quality", 0.52)
            ),
            psychology_market_against_weight=float(
                strategy_raw.get("psychology_market_against_weight", 0.18)
            ),
            psychology_stop_hunt_lookback=int(
                strategy_raw.get("psychology_stop_hunt_lookback", 20)
            ),
            psychology_strong_signal_score=float(
                strategy_raw.get("psychology_strong_signal_score", 88.0)
            ),
            market_event_filter_enabled=bool(
                strategy_raw.get("market_event_filter_enabled", False)
            ),
            event_block_trap_score=float(
                strategy_raw.get("event_block_trap_score", 0.70)
            ),
            event_reduce_trap_score=float(
                strategy_raw.get("event_reduce_trap_score", 0.45)
            ),
            event_min_confirmation_score=float(
                strategy_raw.get("event_min_confirmation_score", 0.55)
            ),
            event_min_risk_multiplier=float(
                strategy_raw.get("event_min_risk_multiplier", 0.35)
            ),
            event_late_move_return_10=float(
                strategy_raw.get("event_late_move_return_10", 0.018)
            ),
            event_extreme_move_return_10=float(
                strategy_raw.get("event_extreme_move_return_10", 0.035)
            ),
            event_orderbook_opposition=float(
                strategy_raw.get("event_orderbook_opposition", 0.25)
            ),
            event_min_oi_change_for_continuation=float(
                strategy_raw.get("event_min_oi_change_for_continuation", 0.0015)
            ),
            event_taker_pressure_threshold=float(
                strategy_raw.get("event_taker_pressure_threshold", 0.04)
            ),
            event_liquidation_pressure_threshold=float(
                strategy_raw.get("event_liquidation_pressure_threshold", 0.25)
            ),
            event_strong_signal_score=float(
                strategy_raw.get("event_strong_signal_score", 90.0)
            ),
            event_strong_confirmation_score=float(
                strategy_raw.get("event_strong_confirmation_score", 0.72)
            ),
            coin_type_routing_enabled=bool(
                strategy_raw.get("coin_type_routing_enabled", False)
            ),
            coin_type_disabled_types=[
                str(name)
                for name in strategy_raw.get("coin_type_disabled_types", [])
            ],
            coin_type_strong_signal_score=float(
                strategy_raw.get("coin_type_strong_signal_score", 90.0)
            ),
            coin_type_meme_score_add=float(
                strategy_raw.get("coin_type_meme_score_add", 5.0)
            ),
            coin_type_liquidation_score_add=float(
                strategy_raw.get("coin_type_liquidation_score_add", 3.0)
            ),
            coin_type_large_alt_short_score_add=float(
                strategy_raw.get("coin_type_large_alt_short_score_add", 0.0)
            ),
            coin_type_chop_score_add=float(
                strategy_raw.get("coin_type_chop_score_add", 10.0)
            ),
            coin_type_thin_liquidity_score_add=float(
                strategy_raw.get("coin_type_thin_liquidity_score_add", 14.0)
            ),
            coin_type_new_listing_score_add=float(
                strategy_raw.get("coin_type_new_listing_score_add", 12.0)
            ),
            coin_type_major_risk_multiplier=float(
                strategy_raw.get("coin_type_major_risk_multiplier", 0.75)
            ),
            coin_type_large_alt_risk_multiplier=float(
                strategy_raw.get("coin_type_large_alt_risk_multiplier", 0.85)
            ),
            coin_type_meme_risk_multiplier=float(
                strategy_raw.get("coin_type_meme_risk_multiplier", 0.62)
            ),
            coin_type_liquidation_risk_multiplier=float(
                strategy_raw.get("coin_type_liquidation_risk_multiplier", 0.78)
            ),
            coin_type_trend_high_vol_risk_multiplier=float(
                strategy_raw.get("coin_type_trend_high_vol_risk_multiplier", 1.05)
            ),
            coin_type_chop_risk_multiplier=float(
                strategy_raw.get("coin_type_chop_risk_multiplier", 0.30)
            ),
            coin_type_thin_liquidity_risk_multiplier=float(
                strategy_raw.get("coin_type_thin_liquidity_risk_multiplier", 0.18)
            ),
            coin_type_max_spread_for_thin_liquidity=float(
                strategy_raw.get("coin_type_max_spread_for_thin_liquidity", 0.0025)
            ),
            coin_type_meme_late_chase_return=float(
                strategy_raw.get("coin_type_meme_late_chase_return", 0.026)
            ),
            coin_type_liquidation_strong_score=float(
                strategy_raw.get("coin_type_liquidation_strong_score", 94.0)
            ),
            coin_type_liquidation_min_aligned_return_3=float(
                strategy_raw.get(
                    "coin_type_liquidation_min_aligned_return_3",
                    0.004,
                )
            ),
            coin_type_liquidation_min_trend_quality=float(
                strategy_raw.get("coin_type_liquidation_min_trend_quality", 0.62)
            ),
            coin_type_liquidation_max_whipsaw=float(
                strategy_raw.get("coin_type_liquidation_max_whipsaw", 0.40)
            ),
            coin_type_liquidation_min_taker_pressure=float(
                strategy_raw.get("coin_type_liquidation_min_taker_pressure", 0.04)
            ),
            coin_type_liquidation_min_oi_change=float(
                strategy_raw.get("coin_type_liquidation_min_oi_change", 0.004)
            ),
            market_regime_guard_enabled=bool(
                strategy_raw.get("market_regime_guard_enabled", False)
            ),
            regime_guard_lookback_bars=int(
                strategy_raw.get("regime_guard_lookback_bars", 12)
            ),
            regime_defensive_score=float(
                strategy_raw.get("regime_defensive_score", 0.52)
            ),
            regime_block_score=float(
                strategy_raw.get("regime_block_score", 0.78)
            ),
            regime_min_risk_multiplier=float(
                strategy_raw.get("regime_min_risk_multiplier", 0.30)
            ),
            regime_score_add=float(strategy_raw.get("regime_score_add", 6.0)),
            regime_strong_signal_score=float(
                strategy_raw.get("regime_strong_signal_score", 90.0)
            ),
            regime_trap_ratio_threshold=float(
                strategy_raw.get("regime_trap_ratio_threshold", 0.35)
            ),
            regime_chop_efficiency_threshold=float(
                strategy_raw.get("regime_chop_efficiency_threshold", 0.16)
            ),
            regime_hard_block_direction_enabled=bool(
                strategy_raw.get("regime_hard_block_direction_enabled", False)
            ),
            regime_direction_block_min_breadth=float(
                strategy_raw.get("regime_direction_block_min_breadth", 0.10)
            ),
            regime_major_trend_block_long_below=float(
                strategy_raw.get("regime_major_trend_block_long_below", -0.003)
            ),
            regime_major_trend_block_short_above=float(
                strategy_raw.get("regime_major_trend_block_short_above", 0.003)
            ),
            variant_allocator_enabled=bool(
                strategy_raw.get("variant_allocator_enabled", False)
            ),
            variant_allocator_min_trades=int(
                strategy_raw.get("variant_allocator_min_trades", 4)
            ),
            variant_allocator_lookback_trades=int(
                strategy_raw.get("variant_allocator_lookback_trades", 12)
            ),
            variant_allocator_min_net_pnl=float(
                strategy_raw.get("variant_allocator_min_net_pnl", -8.0)
            ),
            variant_allocator_min_win_rate=float(
                strategy_raw.get("variant_allocator_min_win_rate", 0.35)
            ),
            variant_allocator_min_risk_multiplier=float(
                strategy_raw.get("variant_allocator_min_risk_multiplier", 0.35)
            ),
            variant_allocator_block_loss_streak=int(
                strategy_raw.get("variant_allocator_block_loss_streak", 4)
            ),
            variant_allocator_strong_signal_score=float(
                strategy_raw.get("variant_allocator_strong_signal_score", 88.0)
            ),
            portfolio_symbol_side_quality_enabled=bool(
                strategy_raw.get("portfolio_symbol_side_quality_enabled", False)
            ),
            portfolio_symbol_side_quality_min_trades=int(
                strategy_raw.get("portfolio_symbol_side_quality_min_trades", 0)
            ),
            portfolio_symbol_side_quality_lookback_trades=int(
                strategy_raw.get("portfolio_symbol_side_quality_lookback_trades", 0)
            ),
            portfolio_symbol_side_quality_min_net_pnl=float(
                strategy_raw.get("portfolio_symbol_side_quality_min_net_pnl", 0.0)
            ),
            portfolio_symbol_side_quality_min_win_rate=float(
                strategy_raw.get("portfolio_symbol_side_quality_min_win_rate", 0.0)
            ),
            portfolio_symbol_side_quality_bypass_score=float(
                strategy_raw.get("portfolio_symbol_side_quality_bypass_score", 0.0)
            ),
            portfolio_symbol_profit_lock_enabled=bool(
                strategy_raw.get("portfolio_symbol_profit_lock_enabled", False)
            ),
            portfolio_symbol_profit_lock_net_pnl=float(
                strategy_raw.get("portfolio_symbol_profit_lock_net_pnl", 0.0)
            ),
            portfolio_symbol_profit_lock_bypass_score=float(
                strategy_raw.get("portfolio_symbol_profit_lock_bypass_score", 0.0)
            ),
            meta_model_enabled=bool(
                strategy_raw.get("meta_model_enabled", False)
            ),
            meta_model_path=str(strategy_raw.get("meta_model_path", "")),
            meta_model_min_prob=float(
                strategy_raw.get("meta_model_min_prob", 0.0)
            ),
            meta_model_risk_scale_min=float(
                strategy_raw.get("meta_model_risk_scale_min", 0.0)
            ),
            high_vol_scalp_enabled=bool(
                strategy_raw.get("high_vol_scalp_enabled", False)
            ),
            high_vol_scalp_min_opportunity_score=float(
                strategy_raw.get("high_vol_scalp_min_opportunity_score", 70.0)
            ),
            high_vol_scalp_coin_type_min_score=float(
                strategy_raw.get("high_vol_scalp_coin_type_min_score", 76.0)
            ),
            high_vol_scalp_min_aligned_return_10=float(
                strategy_raw.get("high_vol_scalp_min_aligned_return_10", 0.014)
            ),
            high_vol_scalp_min_aligned_return_3=float(
                strategy_raw.get("high_vol_scalp_min_aligned_return_3", -0.002)
            ),
            high_vol_scalp_min_trend_strength=float(
                strategy_raw.get("high_vol_scalp_min_trend_strength", 0.70)
            ),
            high_vol_scalp_max_whipsaw=float(
                strategy_raw.get("high_vol_scalp_max_whipsaw", 0.68)
            ),
            high_vol_scalp_max_entry_ewma_volatility=float(
                strategy_raw.get("high_vol_scalp_max_entry_ewma_volatility", 0.0)
            ),
            high_vol_continuation_enabled=bool(
                strategy_raw.get("high_vol_continuation_enabled", False)
            ),
            high_vol_continuation_min_direction_prob=float(
                strategy_raw.get("high_vol_continuation_min_direction_prob", 0.80)
            ),
            high_vol_continuation_min_confidence=float(
                strategy_raw.get("high_vol_continuation_min_confidence", 0.42)
            ),
            high_vol_continuation_min_edge=float(
                strategy_raw.get("high_vol_continuation_min_edge", 0.0010)
            ),
            high_vol_continuation_min_aligned_return_10=float(
                strategy_raw.get("high_vol_continuation_min_aligned_return_10", 0.006)
            ),
            high_vol_continuation_min_aligned_return_3=float(
                strategy_raw.get("high_vol_continuation_min_aligned_return_3", -0.006)
            ),
            high_vol_continuation_min_trend_strength=float(
                strategy_raw.get("high_vol_continuation_min_trend_strength", 0.30)
            ),
            high_vol_continuation_max_whipsaw=float(
                strategy_raw.get("high_vol_continuation_max_whipsaw", 0.90)
            ),
            high_vol_continuation_min_volatility=float(
                strategy_raw.get("high_vol_continuation_min_volatility", 0.002)
            ),
        ),
        simulation=SimulationConfig(
            steps=int(simulation_raw.get("steps", 250)),
            interval_seconds=int(simulation_raw.get("interval_seconds", 30)),
            warmup_steps=int(simulation_raw.get("warmup_steps", 0)),
            close_open_positions_on_end=bool(
                simulation_raw.get("close_open_positions_on_end", False)
            ),
            seed=int(simulation_raw.get("seed", 42)),
            initial_prices={
                str(symbol): float(price)
                for symbol, price in simulation_raw.get("initial_prices", {}).items()
            },
            fee_rate=float(simulation_raw.get("fee_rate", 0.0004)),
            slippage_rate=float(simulation_raw.get("slippage_rate", 0.0)),
        ),
        execution=ExecutionConfig(
            taker_slippage_bps=float(
                execution_raw.get("taker_slippage_bps", 5.0)
            ),
            maker_slippage_bps=float(
                execution_raw.get("maker_slippage_bps", 1.0)
            ),
            stop_gap_bps=float(execution_raw.get("stop_gap_bps", 8.0)),
        ),
        universe=UniverseConfig(
            enabled=bool(universe_raw.get("enabled", False)),
            source_exchange=str(universe_raw.get("source_exchange", "BINANCE")),
            quote_asset=str(universe_raw.get("quote_asset", "USDT")),
            top_n=int(universe_raw.get("top_n", 5)),
            candidate_pool_size=int(universe_raw.get("candidate_pool_size", 20)),
            min_quote_volume=float(universe_raw.get("min_quote_volume", 50_000_000.0)),
            min_data_sources=int(universe_raw.get("min_data_sources", 2)),
            exclude_symbols=[
                str(symbol).upper()
                for symbol in universe_raw.get("exclude_symbols", [])
            ],
            selection_quality_gate_enabled=bool(
                universe_raw.get("selection_quality_gate_enabled", False)
            ),
            selection_min_avg_score=float(
                universe_raw.get("selection_min_avg_score", 0.0)
            ),
            selection_min_avg_return_pct=float(
                universe_raw.get("selection_min_avg_return_pct", 0.0)
            ),
            selection_min_positive_return_count=int(
                universe_raw.get("selection_min_positive_return_count", 0)
            ),
            selection_max_top_trend_efficiency=float(
                universe_raw.get("selection_max_top_trend_efficiency", 0.0)
            ),
            selection_no_trade_guard_enabled=bool(
                universe_raw.get("selection_no_trade_guard_enabled", False)
            ),
            selection_variant_routing_enabled=bool(
                universe_raw.get("selection_variant_routing_enabled", False)
            ),
            selection_variant_complementary_names=[
                str(name)
                for name in universe_raw.get(
                    "selection_variant_complementary_names",
                    [],
                )
            ],
            selection_variant_breakout_names=[
                str(name)
                for name in universe_raw.get("selection_variant_breakout_names", [])
            ],
            selection_variant_pullback_names=[
                str(name)
                for name in universe_raw.get("selection_variant_pullback_names", [])
            ],
            selection_variant_high_edge_names=[
                str(name)
                for name in universe_raw.get("selection_variant_high_edge_names", [])
            ],
        ),
        sentiment=SentimentConfig(
            enabled=bool(sentiment_raw.get("enabled", False)),
            period=str(sentiment_raw.get("period", "5m")),
            limit=int(sentiment_raw.get("limit", 1)),
            refresh_seconds=int(sentiment_raw.get("refresh_seconds", 60)),
            require_data=bool(sentiment_raw.get("require_data", True)),
            min_alignment_score=float(sentiment_raw.get("min_alignment_score", 0.12)),
            strong_signal_confidence=float(
                sentiment_raw.get("strong_signal_confidence", 0.78)
            ),
            max_abs_funding_rate=float(
                sentiment_raw.get("max_abs_funding_rate", 0.0015)
            ),
            max_crowded_long_account=float(
                sentiment_raw.get("max_crowded_long_account", 0.70)
            ),
            min_crowded_short_account=float(
                sentiment_raw.get("min_crowded_short_account", 0.30)
            ),
            block_short_symbol_momentum_above=float(
                sentiment_raw.get("block_short_symbol_momentum_above", 1.0)
            ),
            block_long_symbol_momentum_below=float(
                sentiment_raw.get("block_long_symbol_momentum_below", -1.0)
            ),
            block_short_major_market_above=float(
                sentiment_raw.get("block_short_major_market_above", 1.0)
            ),
            block_long_major_market_below=float(
                sentiment_raw.get("block_long_major_market_below", -1.0)
            ),
        ),
        derivatives=DerivativesConfig(
            enabled=bool(derivatives_raw.get("enabled", False)),
            period=str(derivatives_raw.get("period", "5m")),
            limit=int(derivatives_raw.get("limit", 30)),
            refresh_seconds=int(derivatives_raw.get("refresh_seconds", 300)),
            history_enabled=bool(derivatives_raw.get("history_enabled", False)),
            history_provider=str(derivatives_raw.get("history_provider", "auto")),
            history_cache_dir=str(
                derivatives_raw.get("history_cache_dir", "runs/cache/derivatives")
            ),
            history_max_staleness_seconds=int(
                derivatives_raw.get("history_max_staleness_seconds", 900)
            ),
            coinalyze_api_key_env=str(
                derivatives_raw.get("coinalyze_api_key_env", "COINALYZE_API_KEY")
            ),
            require_data=bool(derivatives_raw.get("require_data", False)),
            strong_signal_confidence=float(
                derivatives_raw.get("strong_signal_confidence", 0.78)
            ),
            allow_strong_signal_bypass=bool(
                derivatives_raw.get("allow_strong_signal_bypass", True)
            ),
            max_abs_funding_rate=float(
                derivatives_raw.get("max_abs_funding_rate", 0.0025)
            ),
            max_crowded_long_ratio=float(
                derivatives_raw.get("max_crowded_long_ratio", 2.50)
            ),
            min_crowded_short_ratio=float(
                derivatives_raw.get("min_crowded_short_ratio", 0.45)
            ),
            hard_block_crowded_positioning=bool(
                derivatives_raw.get("hard_block_crowded_positioning", False)
            ),
            require_taker_flow_alignment=bool(
                derivatives_raw.get("require_taker_flow_alignment", True)
            ),
            min_taker_buy_sell_ratio_for_long=float(
                derivatives_raw.get("min_taker_buy_sell_ratio_for_long", 1.02)
            ),
            max_taker_buy_sell_ratio_for_short=float(
                derivatives_raw.get("max_taker_buy_sell_ratio_for_short", 0.98)
            ),
            hard_block_extreme_taker_flow=bool(
                derivatives_raw.get("hard_block_extreme_taker_flow", False)
            ),
            hard_min_taker_buy_sell_ratio_for_long=float(
                derivatives_raw.get("hard_min_taker_buy_sell_ratio_for_long", 0.90)
            ),
            hard_max_taker_buy_sell_ratio_for_short=float(
                derivatives_raw.get("hard_max_taker_buy_sell_ratio_for_short", 1.20)
            ),
            block_trend_on_oi_drop=bool(
                derivatives_raw.get("block_trend_on_oi_drop", True)
            ),
            max_oi_drop_pct_for_trend=float(
                derivatives_raw.get("max_oi_drop_pct_for_trend", -0.03)
            ),
            min_oi_rise_pct_for_breakout=float(
                derivatives_raw.get("min_oi_rise_pct_for_breakout", 0.0)
            ),
            block_weak_reversal_entries=bool(
                derivatives_raw.get("block_weak_reversal_entries", False)
            ),
            weak_reversal_prior_return_threshold=float(
                derivatives_raw.get("weak_reversal_prior_return_threshold", 0.006)
            ),
            weak_reversal_min_taker_buy_sell_ratio_for_long=float(
                derivatives_raw.get(
                    "weak_reversal_min_taker_buy_sell_ratio_for_long",
                    1.08,
                )
            ),
            weak_reversal_max_taker_buy_sell_ratio_for_short=float(
                derivatives_raw.get(
                    "weak_reversal_max_taker_buy_sell_ratio_for_short",
                    0.92,
                )
            ),
            weak_reversal_min_oi_change_pct=float(
                derivatives_raw.get("weak_reversal_min_oi_change_pct", 0.004)
            ),
            high_vol_scalp_enabled=bool(
                derivatives_raw.get("high_vol_scalp_enabled", False)
            ),
            high_vol_scalp_min_confidence=float(
                derivatives_raw.get("high_vol_scalp_min_confidence", 0.78)
            ),
            high_vol_scalp_min_aligned_return_10=float(
                derivatives_raw.get("high_vol_scalp_min_aligned_return_10", 0.014)
            ),
            high_vol_scalp_min_aligned_return_3=float(
                derivatives_raw.get("high_vol_scalp_min_aligned_return_3", -0.002)
            ),
            high_vol_scalp_min_trend_strength=float(
                derivatives_raw.get("high_vol_scalp_min_trend_strength", 0.70)
            ),
            high_vol_scalp_max_whipsaw=float(
                derivatives_raw.get("high_vol_scalp_max_whipsaw", 0.68)
            ),
            high_vol_scalp_min_abs_oi_change=float(
                derivatives_raw.get("high_vol_scalp_min_abs_oi_change", 0.008)
            ),
            high_vol_scalp_min_taker_buy_sell_ratio_for_long=float(
                derivatives_raw.get(
                    "high_vol_scalp_min_taker_buy_sell_ratio_for_long",
                    0.65,
                )
            ),
            high_vol_scalp_max_taker_buy_sell_ratio_for_short=float(
                derivatives_raw.get(
                    "high_vol_scalp_max_taker_buy_sell_ratio_for_short",
                    1.55,
                )
            ),
            high_vol_scalp_risk_multiplier=float(
                derivatives_raw.get("high_vol_scalp_risk_multiplier", 0.45)
            ),
            high_vol_scalp_max_stop_loss_pct=float(
                derivatives_raw.get("high_vol_scalp_max_stop_loss_pct", 0.026)
            ),
            high_vol_scalp_take_profit_pct=float(
                derivatives_raw.get("high_vol_scalp_take_profit_pct", 0.055)
            ),
            high_vol_scalp_max_hold_seconds=int(
                derivatives_raw.get("high_vol_scalp_max_hold_seconds", 1800)
            ),
            high_vol_scalp_breakeven_after_r=float(
                derivatives_raw.get("high_vol_scalp_breakeven_after_r", 0.9)
            ),
            high_vol_scalp_trailing_after_r=float(
                derivatives_raw.get("high_vol_scalp_trailing_after_r", 1.5)
            ),
            high_vol_scalp_trailing_distance_r=float(
                derivatives_raw.get("high_vol_scalp_trailing_distance_r", 0.9)
            ),
            high_vol_scalp_first_take_profit_r=float(
                derivatives_raw.get("high_vol_scalp_first_take_profit_r", 0.0)
            ),
            high_vol_scalp_first_take_profit_fraction=float(
                derivatives_raw.get("high_vol_scalp_first_take_profit_fraction", 0.0)
            ),
            high_vol_scalp_second_take_profit_r=float(
                derivatives_raw.get("high_vol_scalp_second_take_profit_r", 0.0)
            ),
            high_vol_scalp_second_take_profit_fraction=float(
                derivatives_raw.get("high_vol_scalp_second_take_profit_fraction", 0.0)
            ),
            high_vol_scalp_profit_protection_min_favorable_r=float(
                derivatives_raw.get(
                    "high_vol_scalp_profit_protection_min_favorable_r",
                    0.0,
                )
            ),
            high_vol_scalp_profit_protection_drawdown_r=float(
                derivatives_raw.get("high_vol_scalp_profit_protection_drawdown_r", 0.0)
            ),
            high_vol_scalp_profit_protection_min_current_r=float(
                derivatives_raw.get(
                    "high_vol_scalp_profit_protection_min_current_r",
                    0.0,
                )
            ),
            high_vol_continuation_enabled=bool(
                derivatives_raw.get("high_vol_continuation_enabled", False)
            ),
            high_vol_continuation_min_confidence=float(
                derivatives_raw.get("high_vol_continuation_min_confidence", 0.42)
            ),
            high_vol_continuation_min_aligned_return_10=float(
                derivatives_raw.get("high_vol_continuation_min_aligned_return_10", 0.006)
            ),
            high_vol_continuation_min_aligned_return_3=float(
                derivatives_raw.get("high_vol_continuation_min_aligned_return_3", -0.006)
            ),
            high_vol_continuation_min_trend_strength=float(
                derivatives_raw.get("high_vol_continuation_min_trend_strength", 0.30)
            ),
            high_vol_continuation_max_whipsaw=float(
                derivatives_raw.get("high_vol_continuation_max_whipsaw", 0.90)
            ),
            high_vol_continuation_min_abs_oi_change=float(
                derivatives_raw.get("high_vol_continuation_min_abs_oi_change", 0.004)
            ),
            high_vol_continuation_min_taker_buy_sell_ratio_for_long=float(
                derivatives_raw.get(
                    "high_vol_continuation_min_taker_buy_sell_ratio_for_long",
                    0.92,
                )
            ),
            high_vol_continuation_max_taker_buy_sell_ratio_for_short=float(
                derivatives_raw.get(
                    "high_vol_continuation_max_taker_buy_sell_ratio_for_short",
                    1.08,
                )
            ),
        ),
    )


def _load_toml(path: Path) -> dict[str, Any]:
    if tomllib is not None:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    return _parse_simple_toml(path.read_text(encoding="utf-8"))


def _parse_simple_toml(text: str) -> dict[str, Any]:
    """Parse the limited TOML subset used by configs/paper.toml."""
    result: dict[str, Any] = {}
    section: dict[str, Any] = result

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue

        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            section = result.setdefault(name, {})
            continue

        key, value = line.split("=", 1)
        section[key.strip()] = _parse_value(value.strip())

    return result


def _parse_value(value: str) -> Any:
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value in {"true", "false"}:
        return value == "true"
    if value.startswith("[") and value.endswith("]"):
        body = value[1:-1].strip()
        if not body:
            return []
        return [_parse_value(item.strip()) for item in body.split(",")]
    if value.startswith("{") and value.endswith("}"):
        body = value[1:-1].strip()
        parsed: dict[str, Any] = {}
        if not body:
            return parsed
        for item in body.split(","):
            key, raw = item.split("=", 1)
            parsed[key.strip().strip('"')] = _parse_value(raw.strip())
        return parsed
    try:
        if any(char in value for char in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value
