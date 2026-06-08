from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.connectors.derivatives_history import DerivativesReplay, fetch_derivatives_replay
from bitchange.core.config import AppConfig, StrategyConfig
from bitchange.core.types import (
    MarketSnapshot,
    PortfolioState,
    PositionSide,
    RiskDecision,
    TradeAction,
    TradeIntent,
)
from bitchange.execution.paper import PaperBroker
from bitchange.models.gbm import build_prediction_model
from bitchange.models.meta import MetaModelTradeFilter
from bitchange.models.simple import FeatureBuilder
from bitchange.research import stats
from bitchange.risk.engine import RiskEngine
from bitchange.strategy.coin_type import CoinTypeRouter, CoinTypeStrategyAdapter
from bitchange.strategy.coordinator import StrategyCoordinator
from bitchange.strategy.derivatives_filter import DerivativesSignalFilter
from bitchange.strategy.dynamic import DynamicTradeAdapter
from bitchange.strategy.guard import TradeGuard
from bitchange.strategy.market_events import MarketEventFilter
from bitchange.strategy.market_psychology import (
    MarketPsychologyContext,
    MarketPsychologyFilter,
)
from bitchange.strategy.market_regime import MarketRegimeContext, MarketRegimeGuard
from bitchange.strategy.opportunity import OpportunityScorer
from bitchange.strategy.variant_allocator import VariantAllocator

DAY_MS = 24 * 60 * 60 * 1000


@dataclass(frozen=True)
class Candle:
    symbol: str
    open_time_ms: int
    close_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float

    @property
    def timestamp(self) -> float:
        return self.close_time_ms / 1000


@dataclass
class BacktestRuntime:
    account_id: str
    variant_name: str
    strategy: StrategyConfig
    portfolio: PortfolioState
    coordinator: StrategyCoordinator
    risk_engine: RiskEngine
    broker: PaperBroker
    trade_guard: TradeGuard
    opportunity_scorer: OpportunityScorer | None = None
    coin_type_router: CoinTypeRouter | None = None
    coin_type_adapter: CoinTypeStrategyAdapter | None = None
    market_event_filter: MarketEventFilter | None = None
    market_psychology_filter: MarketPsychologyFilter | None = None
    market_regime_guard: MarketRegimeGuard | None = None
    derivatives_filter: DerivativesSignalFilter | None = None
    variant_allocator: VariantAllocator | None = None
    dynamic_adapter: DynamicTradeAdapter | None = None
    meta_model_filter: MetaModelTradeFilter | None = None
    decisions: int = 0
    allowed: int = 0
    rejected: int = 0
    peak_equity: float = 0.0
    max_drawdown: float = 0.0
    entry_regimes: Counter[str] = field(default_factory=Counter)
    reject_stages: Counter[str] = field(default_factory=Counter)
    signal_candidates: int = 0


def run_binance_backtest(
    config: AppConfig,
    symbols: list[str],
    variants: list[tuple[str, StrategyConfig]],
    days: int,
    interval: str,
    log_path: str | Path,
    cache_dir: str | Path = "runs/cache",
    start_ms: int | None = None,
    end_ms: int | None = None,
    context_symbols: list[str] | None = None,
    model_name: str = "simple",
    model_path: str | Path | None = None,
) -> dict:
    end_ms = end_ms or int(time.time() * 1000)
    start_ms = start_ms or end_ms - days * 24 * 60 * 60 * 1000
    context_symbols = [
        symbol
        for symbol in dict.fromkeys(context_symbols or [])
        if symbol not in set(symbols)
    ]
    fetch_symbols = symbols + context_symbols
    variants = [
        (
            name,
            _scale_backtest_session_limits(
                strategy,
                backtest_seconds=max(1, int((end_ms - start_ms) / 1000)),
                live_session_seconds=max(
                    1,
                    config.simulation.steps * config.simulation.interval_seconds,
                ),
            ),
        )
        for name, strategy in variants
    ]
    fetched_candles_by_symbol = fetch_binance_candles(
        symbols=fetch_symbols,
        interval=interval,
        start_ms=start_ms,
        end_ms=end_ms,
        cache_dir=cache_dir,
    )
    candles_by_symbol = {
        symbol: fetched_candles_by_symbol.get(symbol, [])
        for symbol in symbols
    }
    context_candles_by_symbol = {
        symbol: candles
        for symbol, candles in fetched_candles_by_symbol.items()
        if candles and symbol in set(fetch_symbols)
    }
    derivatives_replay, derivatives_metadata = _load_derivatives_replay(
        config,
        symbols,
        start_ms,
        end_ms,
    )
    corr_matrix_by_day = _load_rolling_corr_matrices(
        symbols=symbols,
        interval=interval,
        start_ms=start_ms,
        end_ms=end_ms,
        cache_dir=cache_dir,
    )
    candle_time_sets = [
        {candle.open_time_ms for candle in candles}
        for candles in candles_by_symbol.values()
        if candles
    ]
    if len(candle_time_sets) != len(symbols):
        missing = [
            symbol
            for symbol, candles in candles_by_symbol.items()
            if not candles
        ]
        raise ValueError(f"No historical candles for: {','.join(missing)}")
    timeline = sorted(set.intersection(*candle_time_sets))
    candles_by_time = {
        symbol: {candle.open_time_ms: candle for candle in candles}
        for symbol, candles in candles_by_symbol.items()
    }
    candle_index_by_symbol_time = {
        symbol: {
            candle.open_time_ms: index
            for index, candle in enumerate(candles)
        }
        for symbol, candles in candles_by_symbol.items()
    }
    context_symbols_available = list(context_candles_by_symbol)
    context_candles_by_time = {
        symbol: {candle.open_time_ms: candle for candle in candles}
        for symbol, candles in context_candles_by_symbol.items()
    }
    context_candle_index_by_symbol_time = {
        symbol: {
            candle.open_time_ms: index
            for index, candle in enumerate(candles)
        }
        for symbol, candles in context_candles_by_symbol.items()
    }
    psychology_lookback = max(
        (
            strategy.psychology_stop_hunt_lookback
            for _, strategy in variants
            if strategy.market_psychology_enabled
        ),
        default=20,
    )
    market_context_by_time = _market_context_by_time(
        context_symbols_available,
        timeline,
        context_candles_by_time,
    )
    regime_lookback = max(
        (
            strategy.regime_guard_lookback_bars
            for _, strategy in variants
            if strategy.market_regime_guard_enabled
        ),
        default=12,
    )
    regime_context_by_time = _market_regime_context_by_time(
        context_symbols_available,
        timeline,
        context_candles_by_symbol,
        context_candle_index_by_symbol_time,
        regime_lookback,
    )

    runtimes = [
        BacktestRuntime(
            account_id=f"acct-{index + 1:02d}",
            variant_name=name,
            strategy=strategy,
            portfolio=PortfolioState(
                starting_equity=config.starting_equity,
                equity=config.starting_equity,
            ),
            coordinator=StrategyCoordinator(
                config=strategy,
                default_risk_fraction=config.risk.max_risk_per_trade_fraction,
                max_leverage=config.risk.max_leverage,
            ),
            risk_engine=RiskEngine(config.risk),
            broker=PaperBroker(
                PortfolioState(
                    starting_equity=config.starting_equity,
                    equity=config.starting_equity,
                ),
                fee_rate=config.simulation.fee_rate,
                taker_slippage_bps=config.execution.taker_slippage_bps,
                maker_slippage_bps=config.execution.maker_slippage_bps,
                stop_gap_bps=config.execution.stop_gap_bps,
            ),
            trade_guard=TradeGuard(strategy),
            opportunity_scorer=(
                OpportunityScorer(strategy)
                if strategy.opportunity_scoring_enabled
                else None
            ),
            coin_type_router=(
                CoinTypeRouter(strategy)
                if strategy.coin_type_routing_enabled
                else None
            ),
            coin_type_adapter=(
                CoinTypeStrategyAdapter(strategy)
                if strategy.coin_type_routing_enabled
                else None
            ),
            market_psychology_filter=(
                MarketPsychologyFilter(strategy)
                if strategy.market_psychology_enabled
                else None
            ),
            market_event_filter=(
                MarketEventFilter(strategy)
                if strategy.market_event_filter_enabled
                else None
            ),
            market_regime_guard=(
                MarketRegimeGuard(strategy)
                if strategy.market_regime_guard_enabled
                else None
            ),
            derivatives_filter=(
                DerivativesSignalFilter(config.derivatives)
                if config.derivatives.enabled and derivatives_replay is not None
                else None
            ),
            variant_allocator=(
                VariantAllocator(strategy)
                if strategy.variant_allocator_enabled
                else None
            ),
            dynamic_adapter=(
                DynamicTradeAdapter(
                    strategy,
                    fee_rate=config.simulation.fee_rate,
                    slippage_rate=config.simulation.slippage_rate,
                )
                if strategy.dynamic_parameters_enabled
                else None
            ),
            meta_model_filter=(
                MetaModelTradeFilter(strategy)
                if strategy.meta_model_enabled
                else None
            ),
            peak_equity=config.starting_equity,
        )
        for index, (name, strategy) in enumerate(variants)
    ]
    for runtime in runtimes:
        runtime.portfolio = runtime.broker.portfolio

    feature_builder = FeatureBuilder(base_exchange=config.base_exchange)
    prediction_model = build_prediction_model(model_name, model_path)
    resolved_model_path = str(getattr(prediction_model, "model_path", model_path) or "")
    base_coin_type_router = (
        CoinTypeRouter(config.strategy)
        if config.strategy.coin_type_routing_enabled
        else None
    )
    last_prices: dict[str, float] = {}
    skipped = 0

    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "event": "backtest_start",
                    "symbols": symbols,
                    "context_symbols": context_symbols_available,
                    "interval": interval,
                    "prediction_model": model_name,
                    "prediction_model_path": resolved_model_path,
                    "days": days,
                    "bars": len(timeline),
                    "accounts": [
                        {
                            "account_id": runtime.account_id,
                            "variant_name": runtime.variant_name,
                            "strategy": asdict(runtime.strategy),
                        }
                        for runtime in runtimes
                    ],
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        for step, open_time in enumerate(timeline):
            corr_matrix = corr_matrix_by_day.get(_day_number(open_time), {})
            for runtime in runtimes:
                runtime.portfolio.corr_matrix = corr_matrix
                runtime.trade_guard.begin_cycle()
            remaining_seconds = max(0, (len(timeline) - step - 1) * _interval_seconds(interval))
            for symbol in symbols:
                candle = candles_by_time.get(symbol, {}).get(open_time)
                if candle is None:
                    skipped += len(runtimes)
                    continue

                last_prices[symbol] = candle.close
                derivatives_snapshot = (
                    derivatives_replay.snapshot(symbol, open_time)
                    if derivatives_replay is not None
                    else None
                )
                funding_timestamps_ms = _funding_timestamps_ms(
                    candle.open_time_ms,
                    candle.close_time_ms,
                )
                funding_rate = _funding_rate_from_derivatives(derivatives_snapshot)
                for runtime in runtimes:
                    for funding_timestamp_ms in funding_timestamps_ms:
                        funding_event = runtime.broker.apply_funding(
                            symbol,
                            funding_rate,
                            funding_timestamp_ms / 1000,
                        )
                        if funding_event is not None:
                            handle.write(
                                json.dumps(
                                    {
                                        "event": "funding_event",
                                        "step": step,
                                        "timestamp": funding_timestamp_ms / 1000,
                                        "account_id": runtime.account_id,
                                        "variant_name": runtime.variant_name,
                                        "symbol": symbol,
                                        "funding": funding_event,
                                        "equity": runtime.portfolio.equity,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    closed, partials = _mark_candle_conservative(runtime.broker, candle)
                    runtime.trade_guard.record_partials(partials)
                    runtime.trade_guard.record_close(closed, candle.timestamp)
                    if closed or partials:
                        handle.write(
                            json.dumps(
                                {
                                    "event": "trade_event",
                                    "step": step,
                                    "timestamp": candle.timestamp,
                                    "account_id": runtime.account_id,
                                    "variant_name": runtime.variant_name,
                                    "symbol": symbol,
                                    "price": candle.close,
                                    "derivatives": None,
                                    "coin_type": None,
                                    "features": None,
                                    "prediction": None,
                                    "intent": None,
                                    "decision": None,
                                    "order": None,
                                    "closed_trade": closed,
                                    "partial_closes": partials,
                                    "equity": runtime.portfolio.equity,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                features = feature_builder.build(symbol, [_snapshot_from_candle(candle)])
                base_coin_type_snapshot = (
                    base_coin_type_router.classify(features, derivatives_snapshot)
                    if base_coin_type_router is not None
                    else None
                )
                prediction = prediction_model.predict(
                    features,
                    None
                    if base_coin_type_snapshot is None
                    else base_coin_type_snapshot.coin_type,
                )
                candle_index = candle_index_by_symbol_time[symbol][open_time]
                psychology_context = _psychology_context_from_candles(
                    candles_by_symbol[symbol],
                    candle_index,
                    psychology_lookback,
                    market_context_by_time.get(open_time),
                )
                regime_context = regime_context_by_time.get(open_time)

                for runtime in runtimes:
                    raw_intent = runtime.coordinator.create_intent(
                        prediction,
                        features,
                    )
                    intent = raw_intent
                    # Gate attribution: record which stage first turns an
                    # OPEN intent into HOLD, so we can see exactly where
                    # candidates die instead of guessing.
                    blocked_stage = ""
                    blocked_reason = ""

                    def _trace(new_intent: TradeIntent, stage: str) -> TradeIntent:
                        nonlocal blocked_stage, blocked_reason
                        if (
                            not blocked_stage
                            and intent.action != TradeAction.HOLD
                            and new_intent.action == TradeAction.HOLD
                        ):
                            blocked_stage = stage
                            blocked_reason = new_intent.reason
                        return new_intent

                    if raw_intent.action == TradeAction.HOLD:
                        blocked_stage = "coordinator"
                    else:
                        runtime.signal_candidates += 1

                    if runtime.derivatives_filter is not None:
                        new_intent, derivatives_snapshot = (
                            runtime.derivatives_filter.apply(
                                intent,
                                features,
                                derivatives_snapshot,
                            )
                        )
                        intent = _trace(new_intent, "derivatives")
                    if runtime.opportunity_scorer is not None:
                        intent = _trace(
                            runtime.opportunity_scorer.apply(
                                intent,
                                features,
                                prediction,
                                derivatives_snapshot,
                            ),
                            "opportunity_score",
                        )
                    coin_type_snapshot = None
                    if runtime.coin_type_router is not None:
                        coin_type_snapshot = runtime.coin_type_router.classify(
                            features,
                            derivatives_snapshot,
                        )
                    if runtime.coin_type_adapter is not None:
                        new_intent, coin_type_snapshot = (
                            runtime.coin_type_adapter.apply(
                                intent,
                                features,
                                derivatives_snapshot,
                                coin_type_snapshot,
                            )
                        )
                        intent = _trace(new_intent, "coin_type")
                    if runtime.market_event_filter is not None:
                        new_intent, _event_snapshot = runtime.market_event_filter.apply(
                            intent,
                            features,
                            derivatives_snapshot,
                        )
                        intent = _trace(new_intent, "market_event")
                    if runtime.market_psychology_filter is not None:
                        new_intent, _psychology_snapshot = (
                            runtime.market_psychology_filter.apply(
                                intent,
                                features,
                                psychology_context,
                            )
                        )
                        intent = _trace(new_intent, "market_psychology")
                    if runtime.market_regime_guard is not None:
                        new_intent, _regime_snapshot = runtime.market_regime_guard.apply(
                            intent,
                            features,
                            regime_context,
                        )
                        intent = _trace(new_intent, "market_regime")
                    if runtime.meta_model_filter is not None:
                        intent = _trace(
                            runtime.meta_model_filter.apply(
                                intent,
                                features,
                                prediction,
                                derivatives_snapshot,
                            ),
                            "meta_model",
                        )
                    if runtime.dynamic_adapter is not None:
                        intent = _trace(
                            runtime.dynamic_adapter.apply(
                                intent,
                                features,
                                runtime.portfolio,
                                last_prices,
                            ),
                            "dynamic_adapter",
                        )
                    if runtime.variant_allocator is not None:
                        new_intent, _allocation_snapshot = (
                            runtime.variant_allocator.apply(
                                intent,
                                runtime.broker.closed_trades,
                                runtime.broker.partial_closes,
                            )
                        )
                        intent = _trace(new_intent, "variant_allocator")
                    intent = _trace(
                        runtime.trade_guard.apply(
                            intent,
                            features,
                            remaining_seconds,
                        ),
                        "trade_guard",
                    )
                    if blocked_stage and blocked_stage != "coordinator":
                        runtime.reject_stages[blocked_stage] += 1
                        if blocked_stage == "trade_guard":
                            runtime.reject_stages[
                                "guard:" + _short_reason(blocked_reason)
                            ] += 1
                    opposite_closed = _close_on_opposite_signal(
                        runtime.broker,
                        intent,
                        features.mid_price,
                        features.timestamp,
                    )
                    if opposite_closed is not None:
                        runtime.trade_guard.record_close(
                            opposite_closed,
                            features.timestamp,
                        )
                        intent = replace(
                            intent,
                            action=TradeAction.HOLD,
                            reason=(
                                f"{intent.reason}; closed existing position on opposite signal"
                            ),
                        )

                    if opposite_closed is not None:
                        decision = RiskDecision(
                            False,
                            "Closed existing position on opposite signal; "
                            "no same-bar reversal.",
                        )
                    elif step < config.simulation.warmup_steps:
                        decision = RiskDecision(
                            False,
                            "Warmup step "
                            f"{step + 1}/{config.simulation.warmup_steps}; no opening orders.",
                        )
                    else:
                        decision = _multi_account_exposure_decision(
                            intent,
                            runtime,
                            runtimes,
                            features.mid_price,
                        )
                        if decision is None:
                            decision = _evaluate_with_portfolio_guard(
                                runtime.risk_engine,
                                intent,
                                runtime.portfolio,
                                features.mid_price,
                                last_prices,
                                features.timestamp,
                            )

                    runtime.decisions += 1
                    order = None
                    if decision.allowed:
                        runtime.allowed += 1
                        order = runtime.broker.execute(
                            decision,
                            features.mid_price,
                            features.timestamp,
                        )
                        if order is not None:
                            runtime.trade_guard.record_open(
                                order.symbol,
                                order.timestamp,
                            )
                            runtime.entry_regimes[features.market_regime] += 1
                    else:
                        runtime.rejected += 1
                        # An intent that survived every strategy gate but was
                        # turned down here was killed by sizing/exposure/risk.
                        if (
                            not blocked_stage
                            and intent.action != TradeAction.HOLD
                            and not opposite_closed
                            and step >= config.simulation.warmup_steps
                        ):
                            runtime.reject_stages["risk_engine"] += 1

                    _update_drawdown(runtime, last_prices)
                    if order or opposite_closed:
                        handle.write(
                            json.dumps(
                                {
                                    "event": "trade_event",
                                    "step": step,
                                    "timestamp": features.timestamp,
                                    "account_id": runtime.account_id,
                                    "variant_name": runtime.variant_name,
                                    "symbol": symbol,
                                    "price": features.mid_price,
                                    "derivatives": (
                                        asdict(derivatives_snapshot)
                                        if derivatives_snapshot is not None
                                        else None
                                    ),
                                    "coin_type": (
                                        asdict(coin_type_snapshot)
                                        if coin_type_snapshot is not None
                                        else None
                                    ),
                                    "features": _features_to_log(features),
                                    "prediction": _prediction_to_log(prediction),
                                    "intent": _intent_to_log(intent, raw_intent),
                                    "decision": _decision_to_log(
                                        decision,
                                        runtime.portfolio,
                                    ),
                                    "order": None
                                    if order is None
                                    else {
                                        "side": order.side.value,
                                        "quantity": order.quantity,
                                        "price": order.price,
                                        "reason": order.reason,
                                    },
                                    "closed_trade": opposite_closed,
                                    "partial_closes": [],
                                    "equity": runtime.portfolio.equity,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

    final_ts = time.time()
    for runtime in runtimes:
        for symbol, price in last_prices.items():
            closed = runtime.broker.close_position(
                symbol,
                price,
                final_ts,
                "backtest_end",
            )
            if closed:
                runtime.trade_guard.record_close(closed, final_ts)
        _update_drawdown(runtime, last_prices)

    summaries = [_runtime_summary(runtime, last_prices) for runtime in runtimes]
    result = {
        "event": "backtest_summary",
        "timestamp": final_ts,
        "symbols": symbols,
        "interval": interval,
        "prediction_model": model_name,
        "prediction_model_path": resolved_model_path,
        "days": days,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "bars": len(timeline),
        "skipped": skipped,
        "derivatives_history": derivatives_metadata,
        "accounts": summaries,
    }
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def run_walk_forward_validation(
    config: AppConfig,
    symbols: list[str],
    variants: list[tuple[str, StrategyConfig]],
    days: int,
    interval: str,
    validation_days: int,
    folds: int,
    log_path: str | Path,
    cache_dir: str | Path = "runs/cache",
    gate_name: str = "60",
    model_name: str = "simple",
    model_path: str | Path | None = None,
) -> dict:
    validation_ms = validation_days * 24 * 60 * 60 * 1000
    covered_ms = min(days * 24 * 60 * 60 * 1000, folds * validation_ms)
    end_ms = int(time.time() * 1000)
    first_start_ms = end_ms - covered_ms
    fold_results = []
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    for fold_index in range(max(1, covered_ms // validation_ms)):
        fold_start_ms = first_start_ms + fold_index * validation_ms
        fold_end_ms = min(fold_start_ms + validation_ms, end_ms)
        fold_log = log_file.with_name(
            f"{log_file.stem}_fold{fold_index + 1}{log_file.suffix}"
        )
        try:
            result = run_binance_backtest(
                config=config,
                symbols=symbols,
                variants=variants,
                days=validation_days,
                interval=interval,
                log_path=fold_log,
                cache_dir=cache_dir,
                start_ms=fold_start_ms,
                end_ms=fold_end_ms,
                model_name=model_name,
                model_path=model_path,
            )
            result["fold"] = fold_index + 1
            result["log"] = str(fold_log)
            fold_results.append(result)
        except ValueError as exc:
            fold_results.append(
                {
                    "event": "validation_fold_error",
                    "fold": fold_index + 1,
                    "start_ms": fold_start_ms,
                    "end_ms": fold_end_ms,
                    "error": str(exc),
                    "log": str(fold_log),
                    "accounts": [],
                }
            )

    aggregate = _aggregate_validation(
        fold_results=fold_results,
        starting_equity=config.starting_equity,
        gate_name=gate_name,
    )
    oos_selection = _select_oos_walk_forward(
        fold_results=fold_results,
        starting_equity=config.starting_equity,
        gate_name="research",
    )
    result = {
        "event": "walk_forward_validation_summary",
        "timestamp": time.time(),
        "symbols": symbols,
        "interval": interval,
        "prediction_model": model_name,
        "prediction_model_path": str(model_path) if model_path else "",
        "days": days,
        "validation_days": validation_days,
        "folds_requested": folds,
        "folds": fold_results,
        "gate_name": gate_name,
        "gate": _validation_gate(gate_name),
        "accounts": aggregate,
        "oos_selection": oos_selection,
    }
    log_file.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def _aggregate_validation(
    fold_results: list[dict],
    starting_equity: float,
    gate_name: str = "60",
) -> list[dict]:
    rows: dict[str, dict] = {}
    for fold in fold_results:
        if not fold.get("accounts"):
            continue
        for account in fold["accounts"]:
            key = account["variant_name"]
            row = rows.setdefault(
                key,
                {
                    "variant_name": key,
                    "windows": 0,
                    "positive_windows": 0,
                    "net_pnl": 0.0,
                    "fees_paid": 0.0,
                    "funding_paid": 0.0,
                    "gross_profit": 0.0,
                    "gross_loss": 0.0,
                    "orders": 0,
                    "long_orders": 0,
                    "short_orders": 0,
                    "wins": 0,
                    "trade_samples": 0,
                    "max_drawdown_pct": 0.0,
                    "by_symbol_net_pnl": {},
                    "entry_regime_counts": Counter(),
                    "reject_stages": Counter(),
                    "signal_candidates": 0,
                },
            )
            row["windows"] += 1
            row["signal_candidates"] += account.get("signal_candidates", 0)
            row["reject_stages"].update(account.get("reject_stages", {}))
            row["positive_windows"] += 1 if account["net_pnl"] > 0 else 0
            row["net_pnl"] += account["net_pnl"]
            row["fees_paid"] += account["fees_paid"]
            row["funding_paid"] += account.get("funding_paid", 0.0)
            row["gross_profit"] += account["gross_profit"]
            row["gross_loss"] += account["gross_loss"]
            row["orders"] += account["orders"]
            row["long_orders"] += account["long_orders"]
            row["short_orders"] += account["short_orders"]
            row["wins"] += account.get("wins", 0)
            row["trade_samples"] += account.get("trade_samples", 0)
            row["max_drawdown_pct"] = max(
                row["max_drawdown_pct"],
                account["max_drawdown_pct"],
            )
            for symbol, pnl in account["by_symbol_net_pnl"].items():
                row["by_symbol_net_pnl"][symbol] = (
                    row["by_symbol_net_pnl"].get(symbol, 0.0) + pnl
                )
            row["entry_regime_counts"].update(account["entry_regime_counts"])

    gate = _validation_gate(gate_name)
    scored = []
    for row in rows.values():
        gross_loss = row["gross_loss"]
        if gross_loss > 0:
            profit_factor = row["gross_profit"] / gross_loss
        else:
            profit_factor = math.inf if row["gross_profit"] > 0 else 0.0
        positive_window_rate = (
            row["positive_windows"] / row["windows"]
            if row["windows"]
            else 0.0
        )
        max_symbol_profit_contribution = _max_symbol_profit_contribution(
            row["by_symbol_net_pnl"]
        )
        passed = (
            row["windows"] >= gate["min_valid_windows"]
            and row["net_pnl"] > 0
            and row["orders"] >= gate["min_orders"]
            and positive_window_rate >= gate["min_positive_window_rate"]
            and profit_factor >= gate["min_profit_factor"]
            and row["max_drawdown_pct"] <= gate["max_drawdown_pct"]
            and (
                max_symbol_profit_contribution
                <= gate["max_symbol_profit_contribution"]
            )
        )
        score = _validation_score(
            net_pnl=row["net_pnl"],
            starting_equity=starting_equity,
            positive_window_rate=positive_window_rate,
            profit_factor=profit_factor,
            max_drawdown_pct=row["max_drawdown_pct"],
            orders=row["orders"],
            max_symbol_profit_contribution=max_symbol_profit_contribution,
            passed=passed,
        )
        row["profit_factor"] = profit_factor
        row["win_rate"] = (
            row["wins"] / row["trade_samples"] if row["trade_samples"] else 0.0
        )
        row["positive_window_rate"] = positive_window_rate
        row["max_symbol_profit_contribution"] = max_symbol_profit_contribution
        row["passed"] = passed
        row["score"] = score
        row["entry_regime_counts"] = dict(row["entry_regime_counts"])
        row["reject_stages"] = dict(row["reject_stages"])
        scored.append(row)

    return sorted(
        scored,
        key=lambda item: (item["passed"], item["score"], item["net_pnl"]),
        reverse=True,
    )


def _variant_fold_returns(
    fold_results: list[dict],
    variant_name: str,
    starting_equity: float,
) -> list[float]:
    """Per-window return series (net_pnl / starting_equity) for one variant."""

    if starting_equity <= 0:
        return []
    returns: list[float] = []
    for fold in fold_results:
        for account in fold.get("accounts", []):
            if account["variant_name"] == variant_name:
                returns.append(account["net_pnl"] / starting_equity)
                break
    return returns


def _select_oos_walk_forward(
    fold_results: list[dict],
    starting_equity: float,
    gate_name: str = "research",
    oos_fraction: float = 0.5,
) -> dict:
    """Honest selection: tune on in-sample folds, judge on out-of-sample folds.

    The existing aggregation ranks every variant on the *same* folds it is
    scored on, so picking the top variant is data snooping. Here the earlier
    folds choose a single variant; only the later (out-of-sample) folds decide
    whether it passed, and the deflated Sharpe ratio charges for the number of
    variants searched.
    """

    gate = _validation_gate(gate_name)
    valid_folds = sorted(
        (fold for fold in fold_results if fold.get("accounts")),
        key=lambda fold: fold.get("fold", 0),
    )
    n_folds = len(valid_folds)
    min_oos = int(gate.get("min_oos_windows", 2))
    if n_folds < min_oos + 1:
        return {
            "selectable": False,
            "reason": (
                f"insufficient_folds: have {n_folds}, "
                f"need at least {min_oos + 1} for IS/OOS split"
            ),
            "passed": False,
            "n_folds": n_folds,
            "gate_name": gate["name"],
        }

    n_oos = max(min_oos, round(n_folds * oos_fraction))
    n_oos = min(n_oos, n_folds - 1)
    is_folds = valid_folds[: n_folds - n_oos]
    oos_folds = valid_folds[n_folds - n_oos:]

    is_ranked = _aggregate_validation(is_folds, starting_equity, gate_name)
    if not is_ranked:
        return {
            "selectable": False,
            "reason": "no_variants_in_sample",
            "passed": False,
            "gate_name": gate["name"],
        }
    selected_name = is_ranked[0]["variant_name"]
    n_trials = len(is_ranked)

    oos_ranked = _aggregate_validation(oos_folds, starting_equity, gate_name)
    oos_by_name = {row["variant_name"]: row for row in oos_ranked}
    oos_row = oos_by_name.get(selected_name)
    if oos_row is None:
        return {
            "selectable": False,
            "reason": f"selected_variant_absent_oos: {selected_name}",
            "passed": False,
            "gate_name": gate["name"],
        }

    oos_returns = _variant_fold_returns(oos_folds, selected_name, starting_equity)
    observed_sharpe = stats.sharpe_ratio(oos_returns)
    skew = stats.skewness(oos_returns)
    kurt = stats.kurtosis(oos_returns)
    p_value = stats.two_sided_p_value(oos_returns)

    trial_sharpes = [
        stats.sharpe_ratio(
            _variant_fold_returns(oos_folds, row["variant_name"], starting_equity)
        )
        for row in oos_ranked
    ]
    variance_of_trials = stats.stdev(trial_sharpes, ddof=1) ** 2 if len(trial_sharpes) > 1 else 0.0
    deflated_sharpe = stats.deflated_sharpe_ratio(
        observed_sharpe,
        len(oos_returns),
        skew,
        kurt,
        n_trials,
        variance_of_trials,
    )

    passed = (
        len(oos_returns) >= min_oos
        and oos_row["orders"] >= int(gate.get("min_oos_orders", 0))
        and oos_row["net_pnl"] > 0
        and deflated_sharpe >= float(gate.get("min_deflated_sharpe", 0.0))
        and p_value <= float(gate.get("max_p_value", 1.0))
    )

    return {
        "selectable": True,
        "passed": passed,
        "gate_name": gate["name"],
        "selected_variant": selected_name,
        "n_trials": n_trials,
        "is_windows": len(is_folds),
        "oos_windows": len(oos_returns),
        "oos_net_pnl": oos_row["net_pnl"],
        "oos_orders": oos_row["orders"],
        "oos_profit_factor": oos_row["profit_factor"],
        "oos_positive_window_rate": oos_row["positive_window_rate"],
        "oos_max_drawdown_pct": oos_row["max_drawdown_pct"],
        "oos_sharpe": round(observed_sharpe, 4),
        "oos_skew": round(skew, 4),
        "oos_kurtosis": round(kurt, 4),
        "deflated_sharpe": round(deflated_sharpe, 4),
        "variance_of_trials": variance_of_trials,
        "p_value": round(p_value, 4),
        "min_deflated_sharpe": float(gate.get("min_deflated_sharpe", 0.0)),
        "max_p_value": float(gate.get("max_p_value", 1.0)),
    }


def _validation_gate(gate_name: str = "60") -> dict:
    normalized = gate_name.lower()
    if normalized in {"research", "oos"}:
        # Out-of-sample research gate: statistically meaningful sample size plus
        # an explicit multiple-testing penalty. Passing this only means the edge
        # survived honest IS/OOS selection, not that it is live-ready.
        return {
            "name": "research",
            "min_valid_windows": 6,
            "min_orders": 200,
            "min_positive_window_rate": 0.55,
            "min_profit_factor": 1.20,
            "max_drawdown_pct": 0.10,
            "max_symbol_profit_contribution": 0.40,
            "min_oos_windows": 3,
            "min_oos_orders": 100,
            "min_deflated_sharpe": 0.95,
            "max_p_value": 0.05,
        }
    if normalized in {"90", "production", "live_candidate"}:
        return {
            "name": "90",
            "min_valid_windows": 8,
            "min_orders": 50,
            "min_positive_window_rate": 0.70,
            "min_profit_factor": 1.50,
            "max_drawdown_pct": 0.05,
            "max_symbol_profit_contribution": 0.35,
            "min_oos_windows": 3,
            "min_oos_orders": 30,
            "min_deflated_sharpe": 0.90,
            "max_p_value": 0.10,
        }
    return {
        "name": "60",
        "min_valid_windows": 3,
        "min_orders": 3,
        "min_positive_window_rate": 0.60,
        "min_profit_factor": 1.25,
        "max_drawdown_pct": 0.03,
        "max_symbol_profit_contribution": 0.75,
        "min_oos_windows": 2,
        "min_oos_orders": 3,
        "min_deflated_sharpe": 0.0,
        "max_p_value": 1.0,
    }


def _validation_score(
    net_pnl: float,
    starting_equity: float,
    positive_window_rate: float,
    profit_factor: float,
    max_drawdown_pct: float,
    orders: int,
    max_symbol_profit_contribution: float,
    passed: bool,
) -> float:
    pf_component = min(profit_factor, 3.0) / 3.0 * 20.0
    pnl_component = max(-10.0, min(20.0, net_pnl / starting_equity * 500.0))
    consistency_component = positive_window_rate * 25.0
    activity_component = min(orders / 8.0, 1.0) * 10.0
    drawdown_penalty = min(max_drawdown_pct / 0.03, 2.0) * 15.0
    concentration_penalty = max(0.0, max_symbol_profit_contribution - 0.35) * 20.0
    gate_bonus = 10.0 if passed else 0.0
    return round(
        25.0
        + pf_component
        + pnl_component
        + consistency_component
        + activity_component
        + gate_bonus
        - drawdown_penalty
        - concentration_penalty,
        2,
    )


def _max_symbol_profit_contribution(by_symbol_net_pnl: dict[str, float]) -> float:
    positive = [value for value in by_symbol_net_pnl.values() if value > 0]
    total_positive = sum(positive)
    if total_positive <= 0:
        return 1.0
    return max(positive) / total_positive


def fetch_binance_candles(
    symbols: list[str],
    interval: str,
    start_ms: int,
    end_ms: int,
    cache_dir: str | Path,
) -> dict[str, list[Candle]]:
    client = BinanceFuturesPublicClient()
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    return {
        symbol: _fetch_symbol_candles(
            client,
            symbol,
            interval,
            start_ms,
            end_ms,
            cache_path,
        )
        for symbol in symbols
    }


def _load_rolling_corr_matrices(
    symbols: list[str],
    interval: str,
    start_ms: int,
    end_ms: int,
    cache_dir: str | Path,
) -> dict[int, dict[str, dict[str, float]]]:
    try:
        corr_candles = fetch_binance_candles(
            symbols=symbols,
            interval=interval,
            start_ms=start_ms - 45 * DAY_MS,
            end_ms=end_ms,
            cache_dir=cache_dir,
        )
    except Exception:  # pragma: no cover - optional risk context
        return {}
    return _rolling_daily_corr_matrices(corr_candles)


def _rolling_daily_corr_matrices(
    candles_by_symbol: dict[str, list[Candle]],
    window_days: int = 30,
) -> dict[int, dict[str, dict[str, float]]]:
    returns_by_symbol = {
        symbol: _daily_returns(candles)
        for symbol, candles in candles_by_symbol.items()
        if candles
    }
    all_days = sorted(
        {
            day
            for returns_by_day in returns_by_symbol.values()
            for day in returns_by_day
        }
    )
    matrices: dict[int, dict[str, dict[str, float]]] = {}
    symbols = sorted(returns_by_symbol)
    for day in all_days:
        matrix = {symbol: {symbol: 1.0} for symbol in symbols}
        for index, left in enumerate(symbols):
            for right in symbols[index + 1:]:
                lookback_days = [
                    item
                    for item in all_days
                    if day - window_days <= item < day
                    and item in returns_by_symbol[left]
                    and item in returns_by_symbol[right]
                ]
                if len(lookback_days) < 5:
                    continue
                corr = _pearson(
                    [returns_by_symbol[left][item] for item in lookback_days],
                    [returns_by_symbol[right][item] for item in lookback_days],
                )
                matrix[left][right] = corr
                matrix[right][left] = corr
        matrices[day] = matrix
    return matrices


def _daily_returns(candles: list[Candle]) -> dict[int, float]:
    closes: dict[int, float] = {}
    for candle in candles:
        if candle.close <= 0:
            continue
        closes[_day_number(candle.open_time_ms)] = candle.close

    returns: dict[int, float] = {}
    days = sorted(closes)
    for index in range(1, len(days)):
        previous_close = closes[days[index - 1]]
        close = closes[days[index]]
        if previous_close > 0 and close > 0:
            returns[days[index]] = math.log(close / previous_close)
    return returns


def _pearson(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right)
    )
    left_var = sum((value - left_mean) ** 2 for value in left)
    right_var = sum((value - right_mean) ** 2 for value in right)
    denominator = math.sqrt(left_var * right_var)
    if denominator <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, numerator / denominator))


def _day_number(timestamp_ms: int) -> int:
    return timestamp_ms // DAY_MS


def _load_derivatives_replay(
    config: AppConfig,
    symbols: list[str],
    start_ms: int,
    end_ms: int,
) -> tuple[DerivativesReplay | None, dict]:
    if not config.derivatives.enabled:
        return None, {"enabled": False}
    if not config.derivatives.history_enabled:
        return None, {
            "enabled": True,
            "history_enabled": False,
            "note": "historical derivatives replay disabled",
        }

    try:
        replay = fetch_derivatives_replay(
            symbols=symbols,
            period=config.derivatives.period,
            start_ms=start_ms,
            end_ms=end_ms,
            cache_dir=config.derivatives.history_cache_dir,
            provider=config.derivatives.history_provider,
            limit=config.derivatives.limit,
            max_staleness_seconds=config.derivatives.history_max_staleness_seconds,
            coinalyze_api_key_env=config.derivatives.coinalyze_api_key_env,
        )
    except Exception as exc:  # noqa: BLE001 - optional external data source
        if config.derivatives.require_data:
            raise
        return None, {
            "enabled": True,
            "history_enabled": True,
            "provider": config.derivatives.history_provider,
            "error": str(exc),
            "coverage": {"symbols": 0, "points": 0},
        }

    coverage = replay.coverage()
    if coverage["points"] <= 0 and config.derivatives.require_data:
        raise ValueError("Historical derivatives replay is required but empty")
    return replay, {
        "enabled": True,
        "history_enabled": True,
        "provider": config.derivatives.history_provider,
        "coverage": coverage,
    }


def _fetch_symbol_candles(
    client: BinanceFuturesPublicClient,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    cache_dir: Path,
) -> list[Candle]:
    cache_file = cache_dir / f"binance_{symbol}_{interval}_{start_ms}_{end_ms}.json"
    if cache_file.exists():
        rows = json.loads(cache_file.read_text(encoding="utf-8"))
    elif covering_cache := _find_covering_binance_candle_cache(
        cache_dir,
        symbol,
        interval,
        start_ms,
        end_ms,
    ):
        rows = json.loads(covering_cache.read_text(encoding="utf-8"))
    else:
        rows = []
        cursor = start_ms
        step_ms = _interval_seconds(interval) * 1000
        while cursor < end_ms:
            chunk = client.get_klines(
                symbol=symbol,
                interval=interval,
                start_time_ms=cursor,
                end_time_ms=end_ms,
                limit=1500,
            )
            if not chunk:
                break
            rows.extend(chunk)
            last_open = int(chunk[-1][0])
            next_cursor = last_open + step_ms
            if next_cursor <= cursor:
                break
            cursor = next_cursor
            if len(chunk) < 1500:
                break
        cache_file.write_text(json.dumps(rows), encoding="utf-8")

    candles = [_parse_candle(symbol, row) for row in rows]
    return [
        candle
        for candle in candles
        if start_ms <= candle.open_time_ms < end_ms and candle.close > 0
    ]


def _find_covering_binance_candle_cache(
    cache_dir: Path,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> Path | None:
    prefix = f"binance_{symbol}_{interval}_"
    best: tuple[int, Path] | None = None
    for path in cache_dir.glob(f"{prefix}*.json"):
        range_part = path.stem.removeprefix(prefix)
        try:
            cached_start_text, cached_end_text = range_part.rsplit("_", 1)
            cached_start = int(cached_start_text)
            cached_end = int(cached_end_text)
        except ValueError:
            continue
        if cached_start <= start_ms and cached_end >= end_ms:
            span = cached_end - cached_start
            if best is None or span < best[0]:
                best = (span, path)
    return None if best is None else best[1]


def _parse_candle(symbol: str, row: list) -> Candle:
    return Candle(
        symbol=symbol,
        open_time_ms=int(row[0]),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        volume=float(row[5]),
        close_time_ms=int(row[6]),
        quote_volume=float(row[7]),
    )


def _snapshot_from_candle(candle: Candle) -> MarketSnapshot:
    return MarketSnapshot(
        exchange="BINANCE",
        symbol=candle.symbol,
        timestamp=candle.timestamp,
        bid=candle.close,
        ask=candle.close,
        last=candle.close,
        bid_size=candle.volume,
        ask_size=candle.volume,
        volume_24h=candle.quote_volume,
    )


def _market_context_by_time(
    symbols: list[str],
    timeline: list[int],
    candles_by_time: dict[str, dict[int, Candle]],
) -> dict[int, dict[str, float]]:
    result = {}
    for open_time in timeline:
        total_volume = 0.0
        weighted_return = 0.0
        positive_volume = 0.0
        for symbol in symbols:
            candle = candles_by_time.get(symbol, {}).get(open_time)
            if candle is None or candle.open <= 0 or candle.close <= 0:
                continue
            quote_volume = max(candle.quote_volume, 0.0)
            if quote_volume <= 0:
                continue
            candle_return = math.log(candle.close / candle.open)
            total_volume += quote_volume
            weighted_return += candle_return * quote_volume
            if candle_return > 0:
                positive_volume += quote_volume

        if total_volume <= 0:
            result[open_time] = {"market_breadth_score": 0.0, "market_return": 0.0}
            continue

        market_return = weighted_return / total_volume
        positive_ratio = positive_volume / total_volume
        breadth_score = _clamp(
            (market_return / 0.012) * 0.60
            + ((positive_ratio - 0.5) * 2.0) * 0.40,
            -1.0,
            1.0,
        )
        result[open_time] = {
            "market_breadth_score": breadth_score,
            "market_return": market_return,
        }
    return result


def _market_regime_context_by_time(
    symbols: list[str],
    timeline: list[int],
    candles_by_symbol: dict[str, list[Candle]],
    candle_index_by_symbol_time: dict[str, dict[int, int]],
    lookback_bars: int,
) -> dict[int, MarketRegimeContext]:
    result = {}
    lookback_bars = max(2, lookback_bars)
    for open_time in timeline:
        total_volume = 0.0
        weighted_return = 0.0
        positive_volume = 0.0
        efficiencies = []
        paths = []
        drawdowns = []
        trap_count = 0
        observed = 0
        timestamp = 0.0

        for symbol in symbols:
            index = candle_index_by_symbol_time.get(symbol, {}).get(open_time)
            if index is None:
                continue
            candles = candles_by_symbol.get(symbol, [])
            if not candles:
                continue
            candle = candles[index]
            timestamp = candle.timestamp
            start = max(0, index - lookback_bars + 1)
            window = candles[start:index + 1]
            if len(window) < 2:
                continue

            closes = [item.close for item in window if item.close > 0]
            if len(closes) < 2:
                continue
            returns = [
                math.log(closes[item] / closes[item - 1])
                for item in range(1, len(closes))
                if closes[item - 1] > 0
            ]
            if not returns:
                continue

            recent_return = math.log(closes[-1] / closes[0]) if closes[0] > 0 else 0.0
            path = sum(abs(value) for value in returns)
            efficiency = abs(recent_return) / path if path > 1e-12 else 0.0
            quote_volume = max(candle.quote_volume, 0.0)
            if quote_volume <= 0:
                quote_volume = 1.0

            total_volume += quote_volume
            weighted_return += recent_return * quote_volume
            if recent_return > 0:
                positive_volume += quote_volume
            efficiencies.append(efficiency)
            paths.append(path)
            drawdowns.append(_window_drawdown(closes))
            if _looks_like_trap(candle, window[:-1]):
                trap_count += 1
            observed += 1

        if observed <= 0 or total_volume <= 0:
            result[open_time] = MarketRegimeContext(timestamp=timestamp)
            continue

        avg_efficiency = sum(efficiencies) / len(efficiencies) if efficiencies else 0.0
        avg_path = sum(paths) / len(paths) if paths else 0.0
        avg_drawdown = sum(drawdowns) / len(drawdowns) if drawdowns else 0.0
        positive_ratio = positive_volume / total_volume
        market_return = weighted_return / total_volume
        breadth_score = _clamp(
            (market_return / 0.035) * 0.60
            + ((positive_ratio - 0.5) * 2.0) * 0.40,
            -1.0,
            1.0,
        )
        result[open_time] = MarketRegimeContext(
            timestamp=timestamp,
            symbols=observed,
            breadth_score=breadth_score,
            positive_ratio=positive_ratio,
            weighted_return=market_return,
            avg_efficiency=avg_efficiency,
            turbulence_score=_clamp(avg_path / 0.12, 0.0, 1.0),
            trap_ratio=trap_count / observed,
            avg_drawdown=avg_drawdown,
        )
    return result


def _window_drawdown(closes: list[float]) -> float:
    peak = closes[0] if closes else 0.0
    max_drawdown = 0.0
    for close in closes:
        peak = max(peak, close)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - close) / peak)
    return max_drawdown


def _looks_like_trap(candle: Candle, history: list[Candle]) -> bool:
    candle_range = candle.high - candle.low
    if candle_range <= 0:
        return False
    upper_wick = (candle.high - max(candle.open, candle.close)) / candle_range
    lower_wick = (min(candle.open, candle.close) - candle.low) / candle_range
    wick_trap = max(upper_wick, lower_wick) >= 0.45
    if not history:
        return wick_trap
    recent_high = max(item.high for item in history)
    recent_low = min(item.low for item in history)
    sweep_high = candle.high > recent_high and candle.close < recent_high
    sweep_low = candle.low < recent_low and candle.close > recent_low
    avg_volume = sum(item.quote_volume for item in history) / len(history)
    volume_spike = avg_volume <= 0 or candle.quote_volume >= avg_volume * 1.5
    return (wick_trap or sweep_high or sweep_low) and volume_spike


def _features_to_log(features) -> dict:
    return {
        "return_1": features.return_1,
        "return_3": features.return_3,
        "return_10": features.return_10,
        "trend_strength": features.trend_strength,
        "trend_quality": features.trend_quality,
        "whipsaw_score": features.whipsaw_score,
        "range_position": features.range_position,
        "ewma_volatility": features.ewma_volatility,
        "order_book_imbalance": features.order_book_imbalance,
        "cross_exchange_spread": features.cross_exchange_spread,
        "max_spread_pct": features.max_spread_pct,
        "market_regime": features.market_regime,
    }


def _prediction_to_log(prediction) -> dict:
    return {
        "direction_prob": prediction.direction_prob,
        "expected_return": prediction.expected_return,
        "confidence": prediction.confidence,
        "trend_return": prediction.trend_return,
        "trend_strength": prediction.trend_strength,
        "slippage_risk": prediction.slippage_risk,
    }


def _intent_to_log(intent: TradeIntent, raw_intent: TradeIntent) -> dict:
    return {
        "action": intent.action.value,
        "raw_action": raw_intent.action.value,
        "confidence": intent.confidence,
        "leverage": intent.leverage,
        "risk_fraction": intent.risk_fraction,
        "stop_loss_pct": intent.stop_loss_pct,
        "take_profit_pct": intent.take_profit_pct,
        "max_hold_seconds": intent.max_hold_seconds,
        "breakeven_after_r": intent.breakeven_after_r,
        "trailing_after_r": intent.trailing_after_r,
        "exit_if_no_profit_after_seconds": intent.exit_if_no_profit_after_seconds,
        "progress_check_seconds": intent.progress_check_seconds,
        "min_progress_r": intent.min_progress_r,
        "first_take_profit_r": intent.first_take_profit_r,
        "first_take_profit_fraction": intent.first_take_profit_fraction,
        "second_take_profit_r": intent.second_take_profit_r,
        "second_take_profit_fraction": intent.second_take_profit_fraction,
        "opportunity_score": intent.opportunity_score,
        "opportunity_tier": intent.opportunity_tier,
        "opportunity_score_bonus": intent.opportunity_score_bonus,
        "max_correlated_accounts": intent.max_correlated_accounts,
        "reason": intent.reason,
    }


def _decision_to_log(decision: RiskDecision, portfolio: PortfolioState) -> dict:
    equity = portfolio.equity
    return {
        "allowed": decision.allowed,
        "reason": decision.reason,
        "risk_fraction": 0.0
        if decision.intent is None
        else decision.intent.risk_fraction,
        "estimated_margin": decision.estimated_margin,
        "estimated_loss": decision.estimated_loss,
        "estimated_loss_fraction": 0.0
        if equity <= 0
        else decision.estimated_loss / equity,
        "portfolio_cooldown_until": portfolio.cooldown_until,
        "recent_trade_results": list(portfolio.recent_trade_results),
    }


def _psychology_context_from_candles(
    candles: list[Candle],
    candle_index: int,
    lookback: int,
    market_context: dict[str, float] | None,
) -> MarketPsychologyContext:
    candle = candles[candle_index]
    start = max(0, candle_index - max(1, lookback))
    history = candles[start:candle_index]
    if history:
        recent_high = max(item.high for item in history)
        recent_low = min(item.low for item in history)
        avg_quote_volume = sum(item.quote_volume for item in history) / len(history)
    else:
        recent_high = 0.0
        recent_low = 0.0
        avg_quote_volume = 0.0
    market_context = market_context or {}
    return MarketPsychologyContext(
        open_price=candle.open,
        high_price=candle.high,
        low_price=candle.low,
        close_price=candle.close,
        quote_volume=candle.quote_volume,
        avg_quote_volume=avg_quote_volume,
        recent_high=recent_high,
        recent_low=recent_low,
        market_breadth_score=float(market_context.get("market_breadth_score", 0.0)),
        market_return=float(market_context.get("market_return", 0.0)),
    )


def _mark_candle_conservative(
    broker: PaperBroker,
    candle: Candle,
) -> tuple[dict[str, float | str] | None, list[dict[str, float | str]]]:
    position = broker.portfolio.positions.get(candle.symbol)
    if position is None:
        return None, []

    # Stop/take-profit settle at their trigger price (stop is checked first, the
    # pessimistic intrabar assumption). For any other exit (time/stall/no-profit
    # timeouts) we must NOT settle at the bar's favorable extreme: that would
    # assume the timer fired exactly at the best tick of the bar, a look-ahead
    # leak. We feed the favorable extreme only to ratchet trailing/breakeven
    # stops (resting orders), then settle the remaining exit at the bar close.
    closed = None
    if position.side.value == "LONG":
        if candle.low <= position.stop_loss:
            closed = broker.mark(candle.symbol, position.stop_loss, candle.timestamp)
        elif candle.high >= position.take_profit:
            closed = broker.mark(candle.symbol, position.take_profit, candle.timestamp)
        else:
            position.update_management(candle.high)
    else:
        if candle.high >= position.stop_loss:
            closed = broker.mark(candle.symbol, position.stop_loss, candle.timestamp)
        elif candle.low <= position.take_profit:
            closed = broker.mark(candle.symbol, position.take_profit, candle.timestamp)
        else:
            position.update_management(candle.low)

    partials = broker.consume_partial_closes()
    if closed is not None or candle.symbol not in broker.portfolio.positions:
        return closed, partials

    closed = broker.mark(candle.symbol, candle.close, candle.timestamp)
    partials.extend(broker.consume_partial_closes())
    return closed, partials


def _funding_timestamps_ms(open_time_ms: int, close_time_ms: int) -> list[int]:
    funding_interval_ms = 8 * 60 * 60 * 1000
    first_boundary = (
        (open_time_ms + funding_interval_ms - 1) // funding_interval_ms
    ) * funding_interval_ms
    if first_boundary > close_time_ms:
        return []

    timestamps = []
    timestamp_ms = first_boundary
    while timestamp_ms <= close_time_ms:
        timestamps.append(timestamp_ms)
        timestamp_ms += funding_interval_ms
    return timestamps


def _funding_rate_from_derivatives(derivatives_snapshot) -> float:
    if derivatives_snapshot is None or derivatives_snapshot.funding_rate is None:
        return 0.0001
    return float(derivatives_snapshot.funding_rate)


def _update_drawdown(runtime: BacktestRuntime, last_prices: dict[str, float]) -> None:
    equity = runtime.portfolio.equity + runtime.portfolio.unrealized_pnl(last_prices)
    runtime.peak_equity = max(runtime.peak_equity, equity)
    if runtime.peak_equity <= 0:
        return
    drawdown = (runtime.peak_equity - equity) / runtime.peak_equity
    runtime.max_drawdown = max(runtime.max_drawdown, drawdown)


def _runtime_summary(
    runtime: BacktestRuntime,
    last_prices: dict[str, float],
) -> dict:
    unrealized = runtime.portfolio.unrealized_pnl(last_prices)
    net_pnl = runtime.portfolio.equity + unrealized - runtime.portfolio.starting_equity
    closed = runtime.broker.closed_trades
    closed_nets = [float(trade["pnl"]) - float(trade["fee"]) for trade in closed]
    partial_nets = [
        float(trade["pnl"]) - float(trade["fee"])
        for trade in runtime.broker.partial_closes
    ]
    funding_nets = [-float(event["fee"]) for event in runtime.broker.funding_events]
    cashflow_nets = closed_nets + partial_nets + funding_nets
    gross_wins = sum(value for value in cashflow_nets if value > 0)
    gross_losses = -sum(value for value in cashflow_nets if value < 0)
    by_symbol: dict[str, float] = {}
    for trade in closed:
        symbol = str(trade["symbol"])
        by_symbol[symbol] = (
            by_symbol.get(symbol, 0.0)
            + float(trade["pnl"])
            - float(trade["fee"])
        )
    for trade in runtime.broker.partial_closes:
        symbol = str(trade["symbol"])
        by_symbol[symbol] = (
            by_symbol.get(symbol, 0.0)
            + float(trade["pnl"])
            - float(trade["fee"])
        )
    for event in runtime.broker.funding_events:
        symbol = str(event["symbol"])
        by_symbol[symbol] = by_symbol.get(symbol, 0.0) - float(event["fee"])

    long_orders = sum(1 for order in runtime.broker.orders if order.side.value == "BUY")
    short_orders = sum(1 for order in runtime.broker.orders if order.side.value == "SELL")
    return {
        "account_id": runtime.account_id,
        "variant_name": runtime.variant_name,
        "equity": runtime.portfolio.equity,
        "starting_equity": runtime.portfolio.starting_equity,
        "realized_pnl": runtime.portfolio.realized_pnl,
        "unrealized_pnl": unrealized,
        "net_pnl": net_pnl,
        "fees_paid": runtime.portfolio.fees_paid,
        "funding_paid": runtime.broker.funding_paid,
        "funding_events": len(runtime.broker.funding_events),
        "max_drawdown_pct": runtime.max_drawdown,
        "orders": len(runtime.broker.orders),
        "long_orders": long_orders,
        "short_orders": short_orders,
        "closed_trades": len(closed),
        "partial_closes": len(runtime.broker.partial_closes),
        "wins": sum(1 for value in cashflow_nets if value > 0),
        "trade_samples": len(cashflow_nets),
        "win_rate": (
            sum(1 for value in cashflow_nets if value > 0) / len(cashflow_nets)
            if cashflow_nets
            else 0.0
        ),
        "profit_factor": gross_wins / gross_losses if gross_losses > 0 else math.inf,
        "gross_profit": gross_wins,
        "gross_loss": gross_losses,
        "avg_trade_net": (
            sum(cashflow_nets) / len(cashflow_nets)
            if cashflow_nets
            else 0.0
        ),
        "by_symbol_net_pnl": by_symbol,
        "entry_regime_counts": dict(runtime.entry_regimes),
        "close_reason_counts": dict(
            Counter(str(trade["reason"]) for trade in runtime.broker.closed_trades)
        ),
        "decisions": runtime.decisions,
        "allowed": runtime.allowed,
        "rejected": runtime.rejected,
        "signal_candidates": runtime.signal_candidates,
        "reject_stages": dict(runtime.reject_stages),
    }


def _short_reason(reason: str) -> str:
    """Coarse bucket for a guard hold reason, for the gate funnel histogram."""

    text = reason.lower()
    if "run-level trade limit" in text:
        return "run_entry_cap"
    if "symbol trade limit" in text:
        return "symbol_entry_cap"
    if "cooldown" in text:
        return "cooldown"
    if "session loss" in text:
        return "session_loss_limit"
    if "rolling symbol quality" in text:
        return "rolling_quality"
    if "order book" in text:
        return "order_book"
    if "extended" in text or "chase" in text:
        return "late_chase"
    if "exhaustion" in text:
        return "exhaustion"
    if "whipsaw" in text or "choppy" in text:
        return "whipsaw"
    if "trend quality" in text:
        return "trend_quality"
    if "volatility" in text:
        return "volatility"
    if "spread" in text:
        return "spread"
    if "target is too thin" in text:
        return "tp_too_thin"
    if "reversal" in text:
        return "reversal_after_loss"
    return "other"


def _interval_seconds(interval: str) -> int:
    unit = interval[-1]
    value = int(interval[:-1])
    if unit == "m":
        return value * 60
    if unit == "h":
        return value * 60 * 60
    if unit == "d":
        return value * 24 * 60 * 60
    raise ValueError(f"Unsupported interval: {interval}")


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _scale_backtest_session_limits(
    strategy: StrategyConfig,
    backtest_seconds: int,
    live_session_seconds: int,
) -> StrategyConfig:
    """Scale run-scoped entry caps when replaying longer historical windows."""
    factor = max(1, math.ceil(backtest_seconds / live_session_seconds))
    if factor <= 1:
        return strategy

    updates = {}
    if strategy.max_entries_per_run > 0:
        updates["max_entries_per_run"] = strategy.max_entries_per_run * factor
    if strategy.max_entries_per_symbol > 0:
        updates["max_entries_per_symbol"] = strategy.max_entries_per_symbol * factor
    if not updates:
        return strategy
    return replace(strategy, **updates)


def _multi_account_exposure_decision(
    intent: TradeIntent,
    runtime: BacktestRuntime,
    runtimes: list[BacktestRuntime],
    current_price: float,
) -> RiskDecision | None:
    cap = runtime.strategy.max_correlated_symbol_side_accounts
    if intent.max_correlated_accounts > 0:
        cap = (
            min(cap, intent.max_correlated_accounts)
            if cap > 0
            else intent.max_correlated_accounts
        )
    if cap <= 0:
        return None
    if intent.action not in {TradeAction.OPEN_LONG, TradeAction.OPEN_SHORT}:
        return None

    realized_symbol_pnl = _cross_account_symbol_realized_pnl(runtimes, intent.symbol)
    symbol_loss_limit = runtime.strategy.symbol_session_loss_limit
    if symbol_loss_limit > 0:
        loss_cap_multiplier = max(1, cap if cap > 0 else 1)
        portfolio_loss_limit = symbol_loss_limit * loss_cap_multiplier
        if realized_symbol_pnl <= -portfolio_loss_limit:
            return RiskDecision(
                False,
                "Cross-account symbol loss guard blocked entry because "
                f"{intent.symbol} realized net PnL across accounts is "
                f"{realized_symbol_pnl:.2f}, below limit "
                f"-{portfolio_loss_limit:.2f}.",
            )
    symbol_mark_to_market_pnl = (
        realized_symbol_pnl
        + _cross_account_symbol_unrealized_pnl(
            runtimes,
            intent.symbol,
            current_price,
        )
    )
    if (
        runtime.strategy.portfolio_symbol_profit_lock_enabled
        and runtime.strategy.portfolio_symbol_profit_lock_net_pnl > 0
        and symbol_mark_to_market_pnl
        >= runtime.strategy.portfolio_symbol_profit_lock_net_pnl
    ):
        bypass_score = runtime.strategy.portfolio_symbol_profit_lock_bypass_score
        if bypass_score <= 0 or intent.opportunity_score < bypass_score:
            return RiskDecision(
                False,
                "Cross-account symbol profit lock blocked entry because "
                f"{intent.symbol} mark-to-market net PnL across accounts is "
                f"{symbol_mark_to_market_pnl:.2f}, above lock "
                f"{runtime.strategy.portfolio_symbol_profit_lock_net_pnl:.2f}; "
                f"score={intent.opportunity_score:.1f}; "
                f"bypass_score={bypass_score:.1f}.",
            )

    desired_side = (
        PositionSide.LONG
        if intent.action == TradeAction.OPEN_LONG
        else PositionSide.SHORT
    )
    opposite_side = (
        PositionSide.SHORT
        if desired_side == PositionSide.LONG
        else PositionSide.LONG
    )
    quality_decision = _cross_account_symbol_side_quality_decision(
        intent,
        runtime,
        runtimes,
        desired_side,
    )
    if quality_decision is not None:
        return quality_decision

    correlated_positions = 0
    opposite_positions = 0
    opposite_unrealized = 0.0
    for candidate in runtimes:
        position = candidate.portfolio.positions.get(intent.symbol)
        if position is None:
            continue
        if position.side == desired_side:
            correlated_positions += 1
        elif position.side == opposite_side:
            opposite_positions += 1
            opposite_unrealized += position.unrealized_pnl(current_price)

    if (
        runtime.strategy.block_opposite_symbol_side_entries
        and opposite_positions > 0
    ):
        min_score = runtime.strategy.opposite_symbol_side_min_score
        min_loss = runtime.strategy.opposite_symbol_side_min_loss_to_flip
        max_flip_accounts = runtime.strategy.opposite_symbol_side_max_accounts
        can_flip = (
            intent.opportunity_score >= min_score
            and opposite_unrealized <= -min_loss
            and (max_flip_accounts <= 0 or correlated_positions < max_flip_accounts)
        )
        if not can_flip:
            return RiskDecision(
                False,
                "Cross-account opposite-side guard blocked entry because "
                f"{opposite_positions} account(s) already hold "
                f"{intent.symbol} {opposite_side.value}; "
                f"opposite_unrealized={opposite_unrealized:.2f}; "
                f"score={intent.opportunity_score:.1f}; "
                f"min_score={min_score:.1f}; min_loss_to_flip={min_loss:.2f}; "
                f"flip_cap={max_flip_accounts}.",
            )

    if correlated_positions < cap:
        return None

    return RiskDecision(
        False,
        "Account correlation guard blocked entry because "
        f"{correlated_positions} account(s) already hold "
        f"{intent.symbol} {desired_side.value}; cap={cap}.",
    )


def _cross_account_symbol_realized_pnl(
    runtimes: list[BacktestRuntime],
    symbol: str,
) -> float:
    total = 0.0
    for runtime in runtimes:
        for trade in runtime.broker.closed_trades:
            if trade.get("symbol") == symbol:
                total += float(trade.get("pnl", 0.0)) - float(trade.get("fee", 0.0))
        for trade in runtime.broker.partial_closes:
            if trade.get("symbol") == symbol:
                total += float(trade.get("pnl", 0.0)) - float(trade.get("fee", 0.0))
    return total


def _cross_account_symbol_unrealized_pnl(
    runtimes: list[BacktestRuntime],
    symbol: str,
    current_price: float,
) -> float:
    total = 0.0
    for runtime in runtimes:
        position = runtime.portfolio.positions.get(symbol)
        if position is not None:
            total += position.unrealized_pnl(current_price)
    return total


def _cross_account_symbol_side_quality_decision(
    intent: TradeIntent,
    runtime: BacktestRuntime,
    runtimes: list[BacktestRuntime],
    desired_side: PositionSide,
) -> RiskDecision | None:
    config = runtime.strategy
    if not config.portfolio_symbol_side_quality_enabled:
        return None
    min_trades = config.portfolio_symbol_side_quality_min_trades
    if min_trades <= 0:
        return None
    lookback = max(
        min_trades,
        config.portfolio_symbol_side_quality_lookback_trades,
    )
    recent = _cross_account_symbol_side_trade_nets(
        runtimes,
        intent.symbol,
        desired_side,
    )[-lookback:]
    if len(recent) < min_trades:
        return None

    recent_net = sum(recent)
    win_rate = sum(1 for value in recent if value > 0) / len(recent)
    net_failed = (
        config.portfolio_symbol_side_quality_min_net_pnl != 0
        and recent_net < config.portfolio_symbol_side_quality_min_net_pnl
    )
    win_failed = (
        config.portfolio_symbol_side_quality_min_win_rate > 0
        and win_rate < config.portfolio_symbol_side_quality_min_win_rate
    )
    if not (net_failed or win_failed):
        return None
    bypass_score = config.portfolio_symbol_side_quality_bypass_score
    if bypass_score > 0 and intent.opportunity_score >= bypass_score:
        return None

    return RiskDecision(
        False,
        "Cross-account symbol-side quality guard blocked entry because "
        f"{intent.symbol} {desired_side.value} recent edge is poor "
        f"(recent_net={recent_net:.2f}, win_rate={win_rate:.2%}, "
        f"trades={len(recent)}, score={intent.opportunity_score:.1f}).",
    )


def _cross_account_symbol_side_trade_nets(
    runtimes: list[BacktestRuntime],
    symbol: str,
    side: PositionSide,
) -> list[float]:
    trades = []
    for runtime in runtimes:
        broker = getattr(runtime, "broker", None)
        for trade in getattr(broker, "closed_trades", []) or []:
            if trade.get("symbol") != symbol or trade.get("side") != side.value:
                continue
            trades.append(
                (
                    float(trade.get("closed_at", 0.0) or 0.0),
                    float(trade.get("pnl", 0.0) or 0.0)
                    - float(trade.get("fee", 0.0) or 0.0),
                )
            )
    trades.sort(key=lambda item: item[0])
    return [net for _, net in trades]


def _evaluate_with_portfolio_guard(
    risk_engine: RiskEngine,
    intent: TradeIntent,
    portfolio: PortfolioState,
    current_price: float,
    last_prices: dict[str, float],
    timestamp: float = 0.0,
) -> RiskDecision:
    mark_to_market_pnl = portfolio.realized_pnl + portfolio.unrealized_pnl(last_prices)
    mark_to_market_loss = -min(mark_to_market_pnl, 0.0)
    max_loss = portfolio.starting_equity * risk_engine.config.max_daily_loss_fraction
    if mark_to_market_loss >= max_loss:
        return RiskDecision(
            False,
            "Mark-to-market daily loss limit reached; no new entries.",
        )
    return risk_engine.evaluate(intent, portfolio, current_price, timestamp)


def _close_on_opposite_signal(
    broker: PaperBroker,
    intent: TradeIntent,
    current_price: float,
    timestamp: float,
) -> dict | None:
    position = broker.portfolio.positions.get(intent.symbol)
    if position is None:
        return None
    if position.side == PositionSide.LONG and intent.action == TradeAction.OPEN_SHORT:
        return broker.close_position(
            intent.symbol,
            current_price,
            timestamp,
            "opposite_signal",
        )
    if position.side == PositionSide.SHORT and intent.action == TradeAction.OPEN_LONG:
        return broker.close_position(
            intent.symbol,
            current_price,
            timestamp,
            "opposite_signal",
        )
    return None
