from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.connectors.derivatives import (
    BinanceDerivativesMetricsCollector,
    derivatives_snapshot_to_log,
)
from bitchange.connectors.real_market import RealMarketPoller
from bitchange.connectors.synthetic import SyntheticMarketStream
from bitchange.core.config import StrategyConfig, load_config
from bitchange.core.types import (
    MarketSnapshot,
    PortfolioState,
    Position,
    PositionSide,
    RiskDecision,
    TradeAction,
    TradeIntent,
)
from bitchange.execution.paper import PaperBroker
from bitchange.execution.live import (
    DEFAULT_ENV_PATH,
    DEFAULT_KILL_SWITCH_PATH,
    LiveAccountSnapshot,
    LiveExecutionReport,
    LiveBroker,
    LiveTradingGuard,
    load_live_env,
)
from bitchange.models.meta import MetaModelTradeFilter
from bitchange.models.simple import FeatureBuilder, SimplePredictionModel
from bitchange.monitoring.live_dashboard import (
    DEFAULT_DASHBOARD_LOG,
    serve_live_dashboard,
)
from bitchange.research.backtest import (
    run_binance_backtest,
    run_walk_forward_validation,
)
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
from bitchange.strategy.sentiment import MarketSentimentFilter
from bitchange.strategy.universe import VolatilityUniverseSelector
from bitchange.strategy.variant_allocator import VariantAllocator


REGIME_MAJOR_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def main() -> None:
    parser = argparse.ArgumentParser(prog="bitchange")
    subparsers = parser.add_subparsers(dest="command", required=True)

    paper = subparsers.add_parser("run-paper", help="Run the MVP paper trading loop.")
    paper.add_argument("--config", default="configs/paper.toml")
    paper.add_argument("--log", default="runs/paper_decisions.jsonl")

    real_paper = subparsers.add_parser(
        "run-real-paper", help="Run paper trading on live public market data."
    )
    real_paper.add_argument("--config", default="configs/real_paper.toml")
    real_paper.add_argument("--log", default="runs/real_paper_decisions.jsonl")

    live_shadow = subparsers.add_parser(
        "run-live-shadow",
        help=(
            "Run live market strategy and Binance order planning in forced dry-run mode; "
            "never places real orders."
        ),
    )
    live_shadow.add_argument("--config", default="configs/real_paper.toml")
    live_shadow.add_argument("--log", default="runs/live_shadow_decisions.jsonl")
    live_shadow.add_argument("--env", default=DEFAULT_ENV_PATH)

    live_auto = subparsers.add_parser(
        "run-live-auto",
        help=(
            "Run the live strategy loop and submit Binance Futures orders when "
            "all live guard switches pass."
        ),
    )
    live_auto.add_argument("--config", default="configs/real_paper.toml")
    live_auto.add_argument("--log", default="runs/live_auto_decisions.jsonl")
    live_auto.add_argument("--env", default=DEFAULT_ENV_PATH)

    multi_paper = subparsers.add_parser(
        "run-real-paper-multi",
        help="Run multi-account paper trading on the same live public market data.",
    )
    multi_paper.add_argument("--config", default="configs/real_paper.toml")
    multi_paper.add_argument("--log", default="runs/real_paper_multi_decisions.jsonl")
    multi_paper.add_argument("--accounts", type=int, default=10)

    scan = subparsers.add_parser(
        "scan-universe", help="Select high-volatility symbols from public market data."
    )
    scan.add_argument("--config", default="configs/real_paper.toml")

    backtest = subparsers.add_parser(
        "backtest-binance",
        help="Backtest strategy variants on Binance futures historical candles.",
    )
    backtest.add_argument("--config", default="configs/real_paper.toml")
    backtest.add_argument("--symbols", default="")
    backtest.add_argument("--days", type=int, default=7)
    backtest.add_argument("--interval", default="5m")
    backtest.add_argument("--accounts", type=int, default=10)
    backtest.add_argument("--model", default="simple", choices=["simple", "gbm"])
    backtest.add_argument("--model-path", default="")
    backtest.add_argument("--log", default="runs/binance_backtest.jsonl")

    validate = subparsers.add_parser(
        "validate-binance",
        help="Run rolling out-of-sample validation with hard promotion gates.",
    )
    validate.add_argument("--config", default="configs/real_paper.toml")
    validate.add_argument("--symbols", default="")
    validate.add_argument("--days", type=int, default=30)
    validate.add_argument("--validation-days", type=int, default=7)
    validate.add_argument("--folds", type=int, default=4)
    validate.add_argument("--interval", default="5m")
    validate.add_argument("--accounts", type=int, default=10)
    validate.add_argument("--gate", default="60", choices=["60", "90", "production"])
    validate.add_argument("--model", default="simple", choices=["simple", "gbm"])
    validate.add_argument("--model-path", default="")
    validate.add_argument("--log", default="runs/binance_validation.jsonl")

    derivatives = subparsers.add_parser(
        "scan-derivatives",
        help="Fetch Binance futures derivatives metrics for symbols.",
    )
    derivatives.add_argument("--symbols", required=True)
    derivatives.add_argument("--period", default="5m")
    derivatives.add_argument("--limit", type=int, default=30)
    derivatives.add_argument("--log", default="")

    live_check = subparsers.add_parser(
        "check-live-account",
        help="Read Binance Futures account state with live API credentials; never places orders.",
    )
    live_check.add_argument("--env", default=DEFAULT_ENV_PATH)
    live_check.add_argument("--kill-switch", default="")

    live_kill = subparsers.add_parser(
        "live-kill-switch",
        help="Inspect or toggle the file-based live trading kill switch.",
    )
    live_kill.add_argument("action", choices=["status", "engage", "clear"])
    live_kill.add_argument("--env", default=DEFAULT_ENV_PATH)
    live_kill.add_argument("--kill-switch", default="")
    live_kill.add_argument("--reason", default="")

    live_dashboard = subparsers.add_parser(
        "live-dashboard",
        help="Serve a read-only local dashboard for live trading logs and account state.",
    )
    live_dashboard.add_argument("--log", default=DEFAULT_DASHBOARD_LOG)
    live_dashboard.add_argument("--env", default=DEFAULT_ENV_PATH)
    live_dashboard.add_argument("--kill-switch", default="")
    live_dashboard.add_argument("--host", default="127.0.0.1")
    live_dashboard.add_argument("--port", type=int, default=8787)
    live_dashboard.add_argument("--refresh-seconds", type=float, default=3.0)
    live_dashboard.add_argument(
        "--no-account",
        action="store_true",
        help="Do not call Binance account read-only endpoints.",
    )

    args = parser.parse_args()

    if args.command == "run-paper":
        run_paper(args.config, args.log)
    elif args.command == "run-real-paper":
        run_real_paper(args.config, args.log)
    elif args.command == "run-live-shadow":
        run_live_shadow(args.config, args.log, args.env)
    elif args.command == "run-live-auto":
        run_live_auto(args.config, args.log, args.env)
    elif args.command == "run-real-paper-multi":
        run_real_paper_multi(args.config, args.log, args.accounts)
    elif args.command == "scan-universe":
        scan_universe(args.config)
    elif args.command == "backtest-binance":
        backtest_binance(
            args.config,
            args.symbols,
            args.days,
            args.interval,
            args.accounts,
            args.model,
            args.model_path,
            args.log,
        )
    elif args.command == "scan-derivatives":
        scan_derivatives(
            args.symbols,
            args.period,
            args.limit,
            args.log,
        )
    elif args.command == "check-live-account":
        check_live_account(args.env, args.kill_switch)
    elif args.command == "live-kill-switch":
        live_kill_switch(args.action, args.env, args.kill_switch, args.reason)
    elif args.command == "live-dashboard":
        serve_live_dashboard(
            log_path=args.log,
            env_path=args.env,
            kill_switch_path=args.kill_switch or DEFAULT_KILL_SWITCH_PATH,
            host=args.host,
            port=args.port,
            include_account=not args.no_account,
            refresh_seconds=args.refresh_seconds,
        )
    elif args.command == "validate-binance":
        validate_binance(
            args.config,
            args.symbols,
            args.days,
            args.validation_days,
            args.folds,
            args.interval,
            args.accounts,
            args.gate,
            args.model,
            args.model_path,
            args.log,
        )


def run_paper(config_path: str, log_path: str) -> None:
    config = load_config(config_path)
    portfolio = PortfolioState(
        starting_equity=config.starting_equity,
        equity=config.starting_equity,
    )
    stream = SyntheticMarketStream(
        symbols=config.symbols,
        exchanges=config.data_exchanges,
        initial_prices=config.simulation.initial_prices,
        steps=config.simulation.steps,
        interval_seconds=config.simulation.interval_seconds,
        seed=config.simulation.seed,
    )
    feature_builder = FeatureBuilder(base_exchange=config.base_exchange)
    prediction_model = SimplePredictionModel()
    coordinator = StrategyCoordinator(
        config=config.strategy,
        default_risk_fraction=config.risk.max_risk_per_trade_fraction,
        max_leverage=config.risk.max_leverage,
    )
    risk_engine = RiskEngine(config.risk)
    broker = PaperBroker(
        portfolio,
        fee_rate=config.simulation.fee_rate,
        taker_slippage_bps=config.execution.taker_slippage_bps,
        maker_slippage_bps=config.execution.maker_slippage_bps,
        stop_gap_bps=config.execution.stop_gap_bps,
    )
    trade_guard = TradeGuard(config.strategy)
    coin_type_router = (
        CoinTypeRouter(config.strategy)
        if config.strategy.coin_type_routing_enabled
        else None
    )

    decisions = 0
    allowed = 0
    rejected = 0
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    last_prices: dict[str, float] = {}
    with log_file.open("w", encoding="utf-8") as handle:
        for step, snapshots in enumerate(stream):
            trade_guard.begin_cycle()
            grouped: dict[str, list] = defaultdict(list)
            for snapshot in snapshots:
                grouped[snapshot.symbol].append(snapshot)

            for symbol in config.symbols:
                features = feature_builder.build(symbol, grouped[symbol])
                last_prices[symbol] = features.mid_price

                closed = broker.mark(symbol, features.mid_price, features.timestamp)
                partial_closes = broker.consume_partial_closes()
                trade_guard.record_partials(partial_closes)
                trade_guard.record_close(closed, features.timestamp)

                coin_type_snapshot = (
                    coin_type_router.classify(features, None)
                    if coin_type_router is not None
                    else None
                )
                prediction = prediction_model.predict(
                    features,
                    None if coin_type_snapshot is None else coin_type_snapshot.coin_type,
                )
                intent = coordinator.create_intent(prediction, features)
                remaining_seconds = (
                    config.simulation.steps - step - 1
                ) * config.simulation.interval_seconds
                intent = trade_guard.apply(intent, features, remaining_seconds)
                if step < config.simulation.warmup_steps:
                    decision = RiskDecision(
                        False,
                        f"Warmup step {step + 1}/{config.simulation.warmup_steps}; no opening orders.",
                    )
                else:
                    decision = _evaluate_with_portfolio_guard(
                        risk_engine,
                        intent,
                        portfolio,
                        features.mid_price,
                        last_prices,
                        features.timestamp,
                    )

                decisions += 1
                if decision.allowed:
                    allowed += 1
                    order = broker.execute(
                        decision,
                        features.mid_price,
                        features.timestamp,
                    )
                    if order is not None:
                        trade_guard.record_open(order.symbol, order.timestamp)
                else:
                    rejected += 1

                handle.write(
                    json.dumps(
                        {
                            "timestamp": features.timestamp,
                            "symbol": symbol,
                            "price": features.mid_price,
                            "features": {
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
                                "market_regime": features.market_regime,
                            },
                            "prediction": {
                                "direction_prob": prediction.direction_prob,
                                "expected_return": prediction.expected_return,
                                "confidence": prediction.confidence,
                                "trend_return": prediction.trend_return,
                                "trend_strength": prediction.trend_strength,
                                "slippage_risk": prediction.slippage_risk,
                            },
                            "coin_type": _coin_type_to_log(coin_type_snapshot),
                            "intent": {
                                "action": intent.action.value,
                                "confidence": intent.confidence,
                                "leverage": intent.leverage,
                                "risk_fraction": intent.risk_fraction,
                                "stop_loss_pct": intent.stop_loss_pct,
                                "take_profit_pct": intent.take_profit_pct,
                                "progress_check_seconds": intent.progress_check_seconds,
                                "min_progress_r": intent.min_progress_r,
                                "first_take_profit_r": intent.first_take_profit_r,
                                "first_take_profit_fraction": intent.first_take_profit_fraction,
                                "second_take_profit_r": intent.second_take_profit_r,
                                "second_take_profit_fraction": intent.second_take_profit_fraction,
                            },
                            "risk": {
                                "allowed": decision.allowed,
                                "reason": decision.reason,
                                "quantity": decision.suggested_quantity,
                                "estimated_margin": decision.estimated_margin,
                                "estimated_loss": decision.estimated_loss,
                            },
                            "partial_closes": partial_closes,
                            "closed_trade": closed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    for symbol, price in last_prices.items():
        broker.mark(symbol, price, stream.start_ts + config.simulation.steps * config.simulation.interval_seconds + 1)

    unrealized = portfolio.unrealized_pnl(last_prices)
    print("bitchange paper run complete")
    print(f"decisions={decisions} allowed={allowed} rejected={rejected}")
    print(
        f"orders={len(broker.orders)} closed_trades={len(broker.closed_trades)} "
        f"partial_closes={len(broker.partial_closes)}"
    )
    print(f"equity={portfolio.equity:.2f} realized_pnl={portfolio.realized_pnl:.2f} unrealized_pnl={unrealized:.2f} fees={portfolio.fees_paid:.2f}")
    print(f"log={log_file}")


def _warm_feature_builder_from_binance(
    config,
    symbols: list[str],
    feature_builder: FeatureBuilder,
) -> dict:
    if config.base_exchange.upper() != "BINANCE":
        return {"enabled": False, "interval": "", "symbols": {}}

    interval = "5m"
    limit = 60
    client = BinanceFuturesPublicClient()
    summary = {"enabled": True, "interval": interval, "symbols": {}}
    for symbol in symbols:
        loaded = 0
        error = ""
        try:
            rows = client.get_klines(symbol, interval=interval, limit=limit)
        except Exception as exc:  # noqa: BLE001 - warmup is best-effort
            rows = []
            error = str(exc)

        for row in rows[-limit:]:
            try:
                close = float(row[4])
                close_time_ms = int(row[6])
                volume = float(row[5]) if len(row) > 5 else 0.0
                quote_volume = float(row[7]) if len(row) > 7 else 0.0
            except (TypeError, ValueError, IndexError):
                continue
            if close <= 0:
                continue
            feature_builder.build(
                symbol,
                [
                    MarketSnapshot(
                        exchange="BINANCE",
                        symbol=symbol,
                        timestamp=close_time_ms / 1000,
                        bid=close,
                        ask=close,
                        last=close,
                        bid_size=volume,
                        ask_size=volume,
                        volume_24h=quote_volume,
                    )
                ],
            )
            loaded += 1

        summary["symbols"][symbol] = {"loaded": loaded, "error": error}
    return summary


def _effective_warmup_steps(config, warmup_summary: dict) -> int:
    configured = config.simulation.warmup_steps
    if not warmup_summary.get("enabled"):
        return configured
    symbols = warmup_summary.get("symbols", {})
    if not symbols:
        return configured
    if all(int(details.get("loaded", 0) or 0) >= 15 for details in symbols.values()):
        return 0
    return configured


def run_real_paper(config_path: str, log_path: str) -> None:
    _run_real_paper(
        config_path=config_path,
        log_path=log_path,
        live_shadow_env="",
    )


def run_live_shadow(config_path: str, log_path: str, env_path: str) -> None:
    _run_real_paper(
        config_path=config_path,
        log_path=log_path,
        live_shadow_env=env_path,
    )


def run_live_auto(config_path: str, log_path: str, env_path: str) -> None:
    _run_real_paper(
        config_path=config_path,
        log_path=log_path,
        live_trade_env=env_path,
    )


def _run_real_paper(
    config_path: str,
    log_path: str,
    live_shadow_env: str = "",
    live_trade_env: str = "",
) -> None:
    if live_shadow_env and live_trade_env:
        raise ValueError("live_shadow_env and live_trade_env cannot both be set.")
    config = load_config(config_path)
    symbols, exchange_overrides = resolve_symbols_and_exchanges(config)
    context_symbols = _context_symbols(symbols)
    portfolio = PortfolioState(
        starting_equity=config.starting_equity,
        equity=config.starting_equity,
    )
    poller = RealMarketPoller(config.data_exchanges)
    feature_builder = FeatureBuilder(base_exchange=config.base_exchange)
    warmup_summary = _warm_feature_builder_from_binance(
        config,
        context_symbols,
        feature_builder,
    )
    effective_warmup_steps = _effective_warmup_steps(config, warmup_summary)
    if warmup_summary["enabled"]:
        loaded = ", ".join(
            f"{symbol}:{details['loaded']}"
            for symbol, details in warmup_summary["symbols"].items()
        )
        print(f"feature warmup from Binance {warmup_summary['interval']}: {loaded}")
        print(f"effective warmup steps={effective_warmup_steps}")
    prediction_model = SimplePredictionModel()
    coordinator = StrategyCoordinator(
        config=config.strategy,
        default_risk_fraction=config.risk.max_risk_per_trade_fraction,
        max_leverage=config.risk.max_leverage,
    )
    risk_engine = RiskEngine(config.risk)
    sentiment_filter = (
        MarketSentimentFilter(config.sentiment) if config.sentiment.enabled else None
    )
    derivatives_collector = (
        BinanceDerivativesMetricsCollector()
        if config.derivatives.enabled
        else None
    )
    derivatives_filter = (
        DerivativesSignalFilter(config.derivatives)
        if config.derivatives.enabled
        else None
    )
    opportunity_scorer = (
        OpportunityScorer(config.strategy)
        if config.strategy.opportunity_scoring_enabled
        else None
    )
    market_psychology_filter = (
        MarketPsychologyFilter(config.strategy)
        if config.strategy.market_psychology_enabled
        else None
    )
    market_event_filter = (
        MarketEventFilter(config.strategy)
        if config.strategy.market_event_filter_enabled
        else None
    )
    market_regime_guard = (
        MarketRegimeGuard(config.strategy)
        if config.strategy.market_regime_guard_enabled
        else None
    )
    variant_allocator = (
        VariantAllocator(config.strategy)
        if config.strategy.variant_allocator_enabled
        else None
    )
    dynamic_adapter = (
        DynamicTradeAdapter(
            config.strategy,
            fee_rate=config.simulation.fee_rate,
            slippage_rate=config.simulation.slippage_rate,
        )
        if config.strategy.dynamic_parameters_enabled
        else None
    )
    meta_model_filter = (
        MetaModelTradeFilter(config.strategy)
        if config.strategy.meta_model_enabled
        else None
    )
    derivatives_cache = {}
    broker = PaperBroker(
        portfolio,
        fee_rate=config.simulation.fee_rate,
        taker_slippage_bps=config.execution.taker_slippage_bps,
        maker_slippage_bps=config.execution.maker_slippage_bps,
        stop_gap_bps=config.execution.stop_gap_bps,
    )
    trade_guard = TradeGuard(config.strategy)
    coin_type_router = (
        CoinTypeRouter(config.strategy)
        if config.strategy.coin_type_routing_enabled
        else None
    )
    coin_type_adapter = (
        CoinTypeStrategyAdapter(config.strategy)
        if config.strategy.coin_type_routing_enabled
        else None
    )
    live_broker = (
        LiveBroker.from_env(
            env_path=live_shadow_env or live_trade_env,
            starting_equity=config.starting_equity,
            max_daily_loss_fraction=config.risk.max_daily_loss_fraction,
            force_dry_run=bool(live_shadow_env),
        )
        if live_shadow_env or live_trade_env
        else None
    )
    live_mode = "shadow" if live_shadow_env else "auto" if live_trade_env else ""
    live_account_snapshot = None
    if live_broker is not None:
        try:
            live_account_snapshot = live_broker.account_snapshot()
            live_equity = _live_account_equity(live_account_snapshot)
            if live_equity > 0:
                portfolio.starting_equity = live_equity
                portfolio.equity = live_equity
                print(
                    "live_sizing_equity="
                    f"{live_equity:.2f} source=binance_wallet_balance "
                    f"config_starting_equity={config.starting_equity:.2f}"
                )
        except Exception as exc:  # noqa: BLE001 - keep strategy startup observable
            print(f"live_account_sync_error={exc}")

    decisions = 0
    allowed = 0
    rejected = 0
    skipped = 0
    fetch_errors = 0
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    last_prices: dict[str, float] = {}

    run_label = (
        "running live shadow trading "
        if live_mode == "shadow"
        else "running live auto trading "
        if live_mode == "auto"
        else "running real-data paper trading "
    )
    print(
        run_label
        + f"steps={config.simulation.steps} interval={config.simulation.interval_seconds}s "
        f"symbols={','.join(symbols)} exchanges={','.join(config.data_exchanges)}"
    )
    extra_context = [symbol for symbol in context_symbols if symbol not in set(symbols)]
    if extra_context:
        print(f"regime_context_symbols={','.join(extra_context)} no_trade=true")
    if live_broker is not None:
        if live_mode == "shadow":
            print("live_shadow_mode=forced_dry_run no_real_orders=true")
        else:
            print("live_auto_mode=enabled order_submission_depends_on_live_guard=true")

    with log_file.open("w", encoding="utf-8") as handle:
        for step in range(config.simulation.steps):
            trade_guard.begin_cycle()
            live_account_sync_error = ""
            live_risk_portfolio = portfolio
            if live_broker is not None:
                try:
                    live_account_snapshot = live_broker.account_snapshot()
                    live_equity = _live_account_equity(live_account_snapshot)
                    if live_equity > 0:
                        portfolio.equity = live_equity
                    live_risk_portfolio = _live_risk_portfolio_snapshot(
                        portfolio,
                        live_account_snapshot,
                        time.time(),
                    )
                except Exception as exc:  # noqa: BLE001 - log and fall back locally
                    live_account_sync_error = str(exc)
            result = poller.poll(context_symbols, exchange_overrides)
            fetch_errors += len(result.errors)
            grouped: dict[str, list] = defaultdict(list)
            for snapshot in result.snapshots:
                grouped[snapshot.symbol].append(snapshot)
            step_features = {}
            for symbol in context_symbols:
                symbol_snapshots = grouped.get(symbol, [])
                has_base = any(
                    snapshot.exchange.upper() == config.base_exchange.upper()
                    for snapshot in symbol_snapshots
                )
                if symbol_snapshots and has_base:
                    step_features[symbol] = feature_builder.build(
                        symbol,
                        symbol_snapshots,
                    )
            regime_context = _regime_context_from_features(step_features.values())

            for symbol in symbols:
                symbol_snapshots = grouped.get(symbol, [])
                has_base = any(
                    snapshot.exchange.upper() == config.base_exchange.upper()
                    for snapshot in symbol_snapshots
                )
                if not symbol_snapshots or not has_base:
                    skipped += 1
                    skipped_at = time.time()
                    handle.write(
                        json.dumps(
                            {
                                "step": step,
                                "timestamp": skipped_at,
                                "symbol": symbol,
                                "skipped": True,
                                "reason": "missing base exchange snapshot",
                                "errors": result.errors,
                                "live_account_sync": {
                                    "error": live_account_sync_error,
                                    "equity": live_risk_portfolio.equity,
                                    "starting_equity": live_risk_portfolio.starting_equity,
                                    "open_positions": len(live_risk_portfolio.positions),
                                    "margin_used": live_risk_portfolio.total_margin_used(),
                                },
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue

                features = step_features[symbol]
                last_prices[symbol] = features.mid_price
                closed = broker.mark(symbol, features.mid_price, features.timestamp)
                partial_closes = broker.consume_partial_closes()
                live_close_execution = None
                live_partial_close_executions = []
                if live_broker is not None and live_mode == "auto":
                    for partial in partial_closes:
                        live_partial_close_executions.append(
                            _submit_live_reduce_close(
                                live_broker,
                                partial,
                                reason=str(partial.get("reason") or "partial_close"),
                                timestamp=features.timestamp,
                            )
                        )
                    if closed is not None:
                        live_close_execution = _submit_live_reduce_close(
                            live_broker,
                            closed,
                            reason=str(closed.get("reason") or "strategy_close"),
                            timestamp=features.timestamp,
                        )
                trade_guard.record_partials(partial_closes)
                trade_guard.record_close(closed, features.timestamp)

                derivatives_snapshot = None
                if derivatives_collector is not None:
                    derivatives_snapshot = _cached_derivatives_snapshot(
                        config,
                        derivatives_collector,
                        derivatives_cache,
                        symbol,
                        features.timestamp,
                    )
                coin_type_snapshot = (
                    coin_type_router.classify(features, derivatives_snapshot)
                    if coin_type_router is not None
                    else None
                )
                prediction = prediction_model.predict(
                    features,
                    None if coin_type_snapshot is None else coin_type_snapshot.coin_type,
                )
                raw_intent = coordinator.create_intent(prediction, features)
                intent = raw_intent
                sentiment_snapshot = None
                if sentiment_filter is not None:
                    intent, sentiment_snapshot = sentiment_filter.apply(raw_intent)
                if derivatives_filter is not None:
                    intent, derivatives_snapshot = derivatives_filter.apply(
                        intent,
                        features,
                        derivatives_snapshot,
                    )
                if opportunity_scorer is not None:
                    intent = opportunity_scorer.apply(
                        intent,
                        features,
                        prediction,
                        derivatives_snapshot,
                    )
                if coin_type_router is not None:
                    coin_type_snapshot = coin_type_router.classify(
                        features,
                        derivatives_snapshot,
                    )
                if coin_type_adapter is not None:
                    intent, coin_type_snapshot = coin_type_adapter.apply(
                        intent,
                        features,
                        derivatives_snapshot,
                        coin_type_snapshot,
                    )
                market_event_snapshot = None
                if market_event_filter is not None:
                    intent, market_event_snapshot = market_event_filter.apply(
                        intent,
                        features,
                        derivatives_snapshot,
                    )
                psychology_snapshot = None
                if market_psychology_filter is not None:
                    intent, psychology_snapshot = market_psychology_filter.apply(
                        intent,
                        features,
                        _psychology_context_from_features(features, regime_context),
                    )
                regime_snapshot = None
                if market_regime_guard is not None:
                    intent, regime_snapshot = market_regime_guard.apply(
                        intent,
                        features,
                        regime_context,
                    )
                if meta_model_filter is not None:
                    intent = meta_model_filter.apply(
                        intent,
                        features,
                        prediction,
                        derivatives_snapshot,
                    )
                if dynamic_adapter is not None:
                    intent = dynamic_adapter.apply(
                        intent,
                        features,
                        live_risk_portfolio,
                        last_prices,
                    )
                allocation_snapshot = None
                if variant_allocator is not None:
                    intent, allocation_snapshot = variant_allocator.apply(
                        intent,
                        broker.closed_trades,
                        broker.partial_closes,
                    )
                remaining_seconds = (
                    config.simulation.steps - step - 1
                ) * config.simulation.interval_seconds
                intent = trade_guard.apply(intent, features, remaining_seconds)
                opposite_closed = _close_on_opposite_signal(
                    broker,
                    intent,
                    features.mid_price,
                    features.timestamp,
                )
                if opposite_closed is not None:
                    if live_broker is not None and live_mode == "auto":
                        live_close_execution = _submit_live_reduce_close(
                            live_broker,
                            opposite_closed,
                            reason="opposite_signal",
                            timestamp=features.timestamp,
                        )
                    trade_guard.record_close(opposite_closed, features.timestamp)
                    closed = opposite_closed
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
                        "Closed existing position on opposite signal; no same-step reversal.",
                    )
                elif step < effective_warmup_steps:
                    decision = RiskDecision(
                        False,
                        f"Warmup step {step + 1}/{effective_warmup_steps}; no opening orders.",
                    )
                else:
                    decision = _evaluate_with_portfolio_guard(
                        risk_engine,
                        intent,
                        live_risk_portfolio,
                        features.mid_price,
                        last_prices,
                        features.timestamp,
                    )

                decisions += 1
                order = None
                live_execution = None
                if decision.allowed:
                    allowed += 1
                    if live_broker is not None:
                        try:
                            live_execution = live_broker.execute(
                                decision,
                                features.mid_price,
                                features.timestamp,
                            )
                        except Exception as exc:  # noqa: BLE001 - log and keep shadowing
                            live_execution = {
                                "error": str(exc),
                                "mode": "live_shadow",
                                "dry_run": True,
                                "placed": False,
                            }
                    should_mirror_order = live_broker is None
                    if isinstance(live_execution, LiveExecutionReport):
                        should_mirror_order = (
                            live_mode == "shadow" or live_execution.placed
                        )
                    if should_mirror_order:
                        order = broker.execute(
                            decision,
                            features.mid_price,
                            features.timestamp,
                        )
                        if order is not None:
                            trade_guard.record_open(order.symbol, order.timestamp)
                else:
                    rejected += 1

                handle.write(
                    json.dumps(
                        {
                            "step": step,
                            "timestamp": features.timestamp,
                            "symbol": symbol,
                            "price": features.mid_price,
                            "source_exchanges": [snap.exchange for snap in symbol_snapshots],
                            "fetch_errors": result.errors,
                            "features": {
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
                            },
                            "prediction": {
                                "direction_prob": prediction.direction_prob,
                                "expected_return": prediction.expected_return,
                                "confidence": prediction.confidence,
                                "trend_return": prediction.trend_return,
                                "trend_strength": prediction.trend_strength,
                                "slippage_risk": prediction.slippage_risk,
                            },
                            "intent": {
                                "action": intent.action.value,
                                "raw_action": raw_intent.action.value,
                                "created_by": intent.created_by,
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
                                "max_correlated_accounts": intent.max_correlated_accounts,
                                "reason": intent.reason,
                            },
                            "sentiment": _sentiment_to_log(sentiment_snapshot),
                            "derivatives": _derivatives_to_log(derivatives_snapshot),
                            "coin_type": _coin_type_to_log(coin_type_snapshot),
                            "market_psychology": _psychology_to_log(
                                psychology_snapshot
                            ),
                            "market_event": _event_to_log(market_event_snapshot),
                            "market_regime": _regime_to_log(regime_snapshot),
                            "variant_allocation": _allocation_to_log(
                                allocation_snapshot
                            ),
                            "risk": {
                                "allowed": decision.allowed,
                                "reason": decision.reason,
                                "quantity": decision.suggested_quantity,
                                "estimated_margin": decision.estimated_margin,
                                "estimated_loss": decision.estimated_loss,
                            },
                            "live_account_sync": None
                            if live_broker is None
                            else {
                                "error": live_account_sync_error,
                                "equity": live_risk_portfolio.equity,
                                "starting_equity": live_risk_portfolio.starting_equity,
                                "open_positions": len(live_risk_portfolio.positions),
                                "margin_used": live_risk_portfolio.total_margin_used(),
                            },
                            "order": None
                            if order is None
                            else {
                                "order_id": order.order_id,
                                "side": order.side.value,
                                "quantity": order.quantity,
                                "price": order.price,
                            },
                            "live_execution": _live_execution_to_log(live_execution),
                            "live_close": _live_execution_to_log(live_close_execution),
                            "live_partial_closes": [
                                _live_execution_to_log(report)
                                for report in live_partial_close_executions
                            ],
                            "partial_closes": partial_closes,
                            "closed_trade": closed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            if step < config.simulation.steps - 1:
                time.sleep(config.simulation.interval_seconds)

    final_ts = time.time()
    forced_closes = []
    for symbol, price in last_prices.items():
        if config.simulation.close_open_positions_on_end:
            closed = broker.close_position(symbol, price, final_ts, "simulation_end")
        else:
            closed = broker.mark(symbol, price, final_ts)
        if closed:
            forced_closes.append(closed)

    if forced_closes:
        with log_file.open("a", encoding="utf-8") as handle:
            for closed in forced_closes:
                handle.write(
                    json.dumps(
                        {
                            "event": "final_close",
                            "timestamp": final_ts,
                            "closed_trade": closed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    unrealized = portfolio.unrealized_pnl(last_prices)
    print(
        "bitchange live shadow run complete"
        if live_broker is not None
        else "bitchange real-data paper run complete"
    )
    print(f"decisions={decisions} allowed={allowed} rejected={rejected} skipped={skipped}")
    print(
        f"orders={len(broker.orders)} closed_trades={len(broker.closed_trades)} "
        f"partial_closes={len(broker.partial_closes)}"
    )
    print(f"end_forced_closes={len(forced_closes)}")
    print(f"fetch_errors={fetch_errors}")
    print(
        f"equity={portfolio.equity:.2f} realized_pnl={portfolio.realized_pnl:.2f} "
        f"unrealized_pnl={unrealized:.2f} fees={portfolio.fees_paid:.2f}"
    )
    print(f"log={log_file}")


@dataclass
class PaperAccountRuntime:
    account_id: str
    variant_name: str
    strategy: StrategyConfig
    portfolio: PortfolioState
    coordinator: StrategyCoordinator
    risk_engine: RiskEngine
    broker: PaperBroker
    trade_guard: TradeGuard
    opportunity_scorer: OpportunityScorer | None = None
    market_psychology_filter: MarketPsychologyFilter | None = None
    coin_type_router: CoinTypeRouter | None = None
    coin_type_adapter: CoinTypeStrategyAdapter | None = None
    market_event_filter: MarketEventFilter | None = None
    market_regime_guard: MarketRegimeGuard | None = None
    variant_allocator: VariantAllocator | None = None
    dynamic_adapter: DynamicTradeAdapter | None = None
    meta_model_filter: MetaModelTradeFilter | None = None
    decisions: int = 0
    allowed: int = 0
    rejected: int = 0


def run_real_paper_multi(config_path: str, log_path: str, accounts: int = 10) -> None:
    config = load_config(config_path)
    symbols, exchange_overrides = resolve_symbols_and_exchanges(config)
    context_symbols = _context_symbols(symbols)
    variants = build_strategy_variants(config.strategy, accounts)
    runtimes = [
        PaperAccountRuntime(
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
            market_psychology_filter=(
                MarketPsychologyFilter(strategy)
                if strategy.market_psychology_enabled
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
        )
        for index, (name, strategy) in enumerate(variants)
    ]
    for runtime in runtimes:
        runtime.portfolio = runtime.broker.portfolio

    poller = RealMarketPoller(config.data_exchanges)
    feature_builder = FeatureBuilder(base_exchange=config.base_exchange)
    warmup_summary = _warm_feature_builder_from_binance(
        config,
        context_symbols,
        feature_builder,
    )
    effective_warmup_steps = _effective_warmup_steps(config, warmup_summary)
    if warmup_summary["enabled"]:
        loaded = ", ".join(
            f"{symbol}:{details['loaded']}"
            for symbol, details in warmup_summary["symbols"].items()
        )
        print(f"feature warmup from Binance {warmup_summary['interval']}: {loaded}")
        print(f"effective warmup steps={effective_warmup_steps}")
    prediction_model = SimplePredictionModel()
    base_coin_type_router = (
        CoinTypeRouter(config.strategy)
        if config.strategy.coin_type_routing_enabled
        else None
    )
    sentiment_filter = (
        MarketSentimentFilter(config.sentiment) if config.sentiment.enabled else None
    )
    derivatives_collector = (
        BinanceDerivativesMetricsCollector()
        if config.derivatives.enabled
        else None
    )
    derivatives_filter = (
        DerivativesSignalFilter(config.derivatives)
        if config.derivatives.enabled
        else None
    )
    derivatives_cache = {}

    fetch_errors = 0
    skipped = 0
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    last_prices: dict[str, float] = {}

    print(
        "running multi-account real-data paper trading "
        f"accounts={len(runtimes)} equity_each={config.starting_equity:.2f} "
        f"steps={config.simulation.steps} interval={config.simulation.interval_seconds}s "
        f"symbols={','.join(symbols)} exchanges={','.join(config.data_exchanges)}"
    )
    extra_context = [symbol for symbol in context_symbols if symbol not in set(symbols)]
    if extra_context:
        print(f"regime_context_symbols={','.join(extra_context)} no_trade=true")
    for runtime in runtimes:
        print(f"  {runtime.account_id}: {runtime.variant_name}")

    with log_file.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "event": "run_start",
                    "accounts": [
                        {
                            "account_id": runtime.account_id,
                            "variant_name": runtime.variant_name,
                            "starting_equity": runtime.portfolio.starting_equity,
                            "strategy": asdict(runtime.strategy),
                        }
                        for runtime in runtimes
                    ],
                    "symbols": symbols,
                    "regime_context_symbols": extra_context,
                    "exchange_overrides": exchange_overrides,
                    "steps": config.simulation.steps,
                    "interval_seconds": config.simulation.interval_seconds,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        for step in range(config.simulation.steps):
            for runtime in runtimes:
                runtime.trade_guard.begin_cycle()
            result = poller.poll(context_symbols, exchange_overrides)
            fetch_errors += len(result.errors)
            grouped: dict[str, list] = defaultdict(list)
            for snapshot in result.snapshots:
                grouped[snapshot.symbol].append(snapshot)
            step_features = {}
            for symbol in context_symbols:
                symbol_snapshots = grouped.get(symbol, [])
                has_base = any(
                    snapshot.exchange.upper() == config.base_exchange.upper()
                    for snapshot in symbol_snapshots
                )
                if symbol_snapshots and has_base:
                    step_features[symbol] = feature_builder.build(
                        symbol,
                        symbol_snapshots,
                    )
            regime_context = _regime_context_from_features(step_features.values())

            for symbol in symbols:
                symbol_snapshots = grouped.get(symbol, [])
                has_base = any(
                    snapshot.exchange.upper() == config.base_exchange.upper()
                    for snapshot in symbol_snapshots
                )
                if not symbol_snapshots or not has_base:
                    skipped += len(runtimes)
                    skipped_at = time.time()
                    handle.write(
                        json.dumps(
                            {
                                "step": step,
                                "timestamp": skipped_at,
                                "symbol": symbol,
                                "skipped": True,
                                "reason": "missing base exchange snapshot",
                                "errors": result.errors,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    continue

                features = step_features[symbol]
                last_prices[symbol] = features.mid_price
                derivatives_snapshot = None
                if derivatives_collector is not None:
                    derivatives_snapshot = _cached_derivatives_snapshot(
                        config,
                        derivatives_collector,
                        derivatives_cache,
                        symbol,
                        features.timestamp,
                    )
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
                remaining_seconds = (
                    config.simulation.steps - step - 1
                ) * config.simulation.interval_seconds

                for runtime in runtimes:
                    closed = runtime.broker.mark(
                        symbol,
                        features.mid_price,
                        features.timestamp,
                    )
                    partial_closes = runtime.broker.consume_partial_closes()
                    runtime.trade_guard.record_partials(partial_closes)
                    runtime.trade_guard.record_close(closed, features.timestamp)

                    raw_intent = runtime.coordinator.create_intent(
                        prediction,
                        features,
                    )
                    intent = raw_intent
                    sentiment_snapshot = None
                    if sentiment_filter is not None:
                        intent, sentiment_snapshot = sentiment_filter.apply(raw_intent)
                    if derivatives_filter is not None:
                        intent, derivatives_snapshot = derivatives_filter.apply(
                            intent,
                            features,
                            derivatives_snapshot,
                        )
                    if runtime.opportunity_scorer is not None:
                        intent = runtime.opportunity_scorer.apply(
                            intent,
                            features,
                            prediction,
                            derivatives_snapshot,
                        )
                    coin_type_snapshot = None
                    if runtime.coin_type_router is not None:
                        coin_type_snapshot = runtime.coin_type_router.classify(
                            features,
                            derivatives_snapshot,
                        )
                    if runtime.coin_type_adapter is not None:
                        intent, coin_type_snapshot = runtime.coin_type_adapter.apply(
                            intent,
                            features,
                            derivatives_snapshot,
                            coin_type_snapshot,
                        )
                    market_event_snapshot = None
                    if runtime.market_event_filter is not None:
                        intent, market_event_snapshot = runtime.market_event_filter.apply(
                            intent,
                            features,
                            derivatives_snapshot,
                        )
                    psychology_snapshot = None
                    if runtime.market_psychology_filter is not None:
                        intent, psychology_snapshot = (
                            runtime.market_psychology_filter.apply(
                                intent,
                                features,
                                _psychology_context_from_features(
                                    features,
                                    regime_context,
                                ),
                            )
                        )
                    regime_snapshot = None
                    if runtime.market_regime_guard is not None:
                        intent, regime_snapshot = runtime.market_regime_guard.apply(
                            intent,
                            features,
                            regime_context,
                        )
                    if runtime.meta_model_filter is not None:
                        intent = runtime.meta_model_filter.apply(
                            intent,
                            features,
                            prediction,
                            derivatives_snapshot,
                        )
                    if runtime.dynamic_adapter is not None:
                        intent = runtime.dynamic_adapter.apply(
                            intent,
                            features,
                            runtime.portfolio,
                            last_prices,
                        )
                    allocation_snapshot = None
                    if runtime.variant_allocator is not None:
                        intent, allocation_snapshot = runtime.variant_allocator.apply(
                            intent,
                            runtime.broker.closed_trades,
                            runtime.broker.partial_closes,
                        )
                    intent = runtime.trade_guard.apply(
                        intent,
                        features,
                        remaining_seconds,
                    )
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
                        closed = opposite_closed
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
                            "no same-step reversal.",
                        )
                    elif step < effective_warmup_steps:
                        decision = RiskDecision(
                            False,
                            "Warmup step "
                            f"{step + 1}/{effective_warmup_steps}; "
                            "no opening orders.",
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
                    else:
                        runtime.rejected += 1

                    handle.write(
                        json.dumps(
                            {
                                "step": step,
                                "timestamp": features.timestamp,
                                "account_id": runtime.account_id,
                                "variant_name": runtime.variant_name,
                                "symbol": symbol,
                                "price": features.mid_price,
                                "source_exchanges": [
                                    snap.exchange for snap in symbol_snapshots
                                ],
                                "fetch_errors": result.errors,
                                "features": _features_to_log(features),
                                "prediction": _prediction_to_log(prediction),
                                "intent": _intent_to_log(intent, raw_intent),
                                "sentiment": _sentiment_to_log(sentiment_snapshot),
                                "derivatives": _derivatives_to_log(derivatives_snapshot),
                                "coin_type": _coin_type_to_log(coin_type_snapshot),
                                "market_psychology": _psychology_to_log(
                                    psychology_snapshot
                                ),
                                "market_event": _event_to_log(market_event_snapshot),
                                "market_regime": _regime_to_log(regime_snapshot),
                                "variant_allocation": _allocation_to_log(
                                    allocation_snapshot
                                ),
                                "risk": {
                                    "allowed": decision.allowed,
                                    "reason": decision.reason,
                                    "quantity": decision.suggested_quantity,
                                    "estimated_margin": decision.estimated_margin,
                                    "estimated_loss": decision.estimated_loss,
                                },
                                "order": None
                                if order is None
                                else {
                                    "order_id": order.order_id,
                                    "side": order.side.value,
                                    "quantity": order.quantity,
                                    "price": order.price,
                                },
                                "partial_closes": partial_closes,
                                "closed_trade": closed,
                                "equity": runtime.portfolio.equity,
                                "fees_paid": runtime.portfolio.fees_paid,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            if step < config.simulation.steps - 1:
                time.sleep(config.simulation.interval_seconds)

    final_ts = time.time()
    forced_closes = []
    for runtime in runtimes:
        for symbol, price in last_prices.items():
            if config.simulation.close_open_positions_on_end:
                closed = runtime.broker.close_position(
                    symbol,
                    price,
                    final_ts,
                    "simulation_end",
                )
            else:
                closed = runtime.broker.mark(symbol, price, final_ts)
            if closed:
                forced_closes.append((runtime, closed))

    if forced_closes:
        with log_file.open("a", encoding="utf-8") as handle:
            for runtime, closed in forced_closes:
                handle.write(
                    json.dumps(
                        {
                            "event": "final_close",
                            "timestamp": final_ts,
                            "account_id": runtime.account_id,
                            "variant_name": runtime.variant_name,
                            "closed_trade": closed,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    summaries = [_account_summary(runtime, last_prices) for runtime in runtimes]
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "event": "run_summary",
                    "timestamp": final_ts,
                    "fetch_errors": fetch_errors,
                    "skipped": skipped,
                    "accounts": summaries,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    print("bitchange multi-account real-data paper run complete")
    print(f"fetch_errors={fetch_errors} skipped={skipped}")
    for summary in summaries:
        print(
            f"{summary['account_id']} {summary['variant_name']} "
            f"equity={summary['equity']:.2f} net_pnl={summary['net_pnl']:.2f} "
            f"orders={summary['orders']} closed={summary['closed_trades']} "
            f"partials={summary['partial_closes']} fees={summary['fees_paid']:.2f}"
        )
    print(f"log={log_file}")


def build_strategy_variants(
    base: StrategyConfig,
    accounts: int = 10,
) -> list[tuple[str, StrategyConfig]]:
    templates = [
        ("crypto_guard_base", base),
        (
            "strict_trend",
            replace(
                base,
                min_edge=max(base.min_edge, 0.0030),
                min_signal_confidence=max(base.min_signal_confidence, 0.74),
                min_trend_quality=max(base.min_trend_quality, 0.66),
                max_whipsaw_score=min_positive(base.max_whipsaw_score, 0.34),
                max_entries_per_run=2,
            ),
        ),
        (
            "pullback_filter",
            replace(
                base,
                max_chase_range_position=0.86,
                max_chase_return_10=0.006,
                min_trend_quality=max(base.min_trend_quality, 0.62),
                max_whipsaw_score=min_positive(base.max_whipsaw_score, 0.36),
            ),
        ),
        (
            "wide_stop_runner",
            replace(
                base,
                volatility_stop_multiplier=4.2,
                min_stop_loss_pct=max(base.min_stop_loss_pct, 0.012),
                max_stop_loss_pct=max(base.max_stop_loss_pct, 0.055),
                target_reward_risk=7.0,
                strong_trend_reward_risk=11.0,
                first_take_profit_r=3.5,
                second_take_profit_r=5.5,
            ),
        ),
        (
            "high_edge_only",
            replace(
                base,
                min_edge=max(base.min_edge, 0.0040),
                min_signal_confidence=max(base.min_signal_confidence, 0.76),
                min_trend_strength=max(base.min_trend_strength, 0.74),
                max_entries_per_run=2,
            ),
        ),
        (
            "anti_whipsaw",
            replace(
                base,
                min_trend_quality=max(base.min_trend_quality, 0.70),
                max_whipsaw_score=min_positive(base.max_whipsaw_score, 0.30),
                max_opposing_order_book_imbalance=0.40,
            ),
        ),
        (
            "confirmed_breakout",
            replace(
                base,
                min_edge=max(base.min_edge, 0.0030),
                min_trend_strength=max(base.min_trend_strength, 0.82),
                max_chase_range_position=0.98,
                max_chase_return_10=0.012,
                target_reward_risk=9.0,
            ),
        ),
        (
            "balanced_more_entries",
            replace(
                base,
                min_edge=max(0.0020, base.min_edge * 0.80),
                min_signal_confidence=min(base.min_signal_confidence, 0.68),
                min_trend_quality=max(0.58, base.min_trend_quality - 0.02),
                max_whipsaw_score=max(base.max_whipsaw_score, 0.45),
                max_entries_per_run=5,
            ),
        ),
        (
            "runner_small_partials",
            replace(
                base,
                first_take_profit_r=4.0,
                first_take_profit_fraction=0.15,
                second_take_profit_r=6.0,
                second_take_profit_fraction=0.20,
                trailing_after_r=5.5,
                strong_trend_reward_risk=15.0,
            ),
        ),
        (
            "loose_control",
            replace(
                base,
                min_edge=0.0018,
                min_signal_confidence=0.66,
                min_trend_strength=0.62,
                min_trend_quality=0.55,
                max_whipsaw_score=0.50,
                target_reward_risk=6.0,
                max_entries_per_run=6,
            ),
        ),
    ]
    if base.active_variant_names:
        active = set(base.active_variant_names)
        templates = [item for item in templates if item[0] in active]
        if not templates:
            templates = [("crypto_guard_base", base)]
    if accounts <= len(templates):
        return templates[:accounts]

    variants = list(templates)
    while len(variants) < accounts:
        index = len(variants)
        template_name, template_strategy = templates[index % len(templates)]
        cycle = index // len(templates) + 1
        variants.append(
            (
                f"{template_name}_{cycle}",
                _satellite_strategy_variant(template_strategy, cycle),
            )
        )
    return variants


def _satellite_strategy_variant(strategy: StrategyConfig, cycle: int) -> StrategyConfig:
    satellite_index = max(0, cycle - 1)
    if satellite_index <= 1:
        return strategy

    defensive_index = satellite_index - 1
    score_add = min(28.0, 14.0 + 4.0 * defensive_index)
    confidence_add = min(0.12, 0.03 + 0.01 * defensive_index)
    quality_add = min(0.12, 0.03 + 0.01 * defensive_index)
    whipsaw_reduce = min(0.14, 0.05 + 0.02 * defensive_index)
    risk_scale = max(0.20, 0.46 - 0.06 * defensive_index)
    entry_cap = (
        max(1, strategy.max_entries_per_run - defensive_index)
        if strategy.max_entries_per_run > 0
        else 0
    )
    correlation_cap = (
        max(1, strategy.max_correlated_symbol_side_accounts - satellite_index)
        if strategy.max_correlated_symbol_side_accounts > 0
        else 0
    )
    max_whipsaw = strategy.max_whipsaw_score
    if max_whipsaw > 0:
        max_whipsaw = max(0.18, max_whipsaw - whipsaw_reduce)

    return replace(
        strategy,
        min_signal_confidence=min(0.92, strategy.min_signal_confidence + confidence_add),
        min_trend_strength=min(0.96, strategy.min_trend_strength + confidence_add),
        min_trend_quality=min(0.90, strategy.min_trend_quality + quality_add),
        max_whipsaw_score=max_whipsaw,
        min_opportunity_score=min(98.0, strategy.min_opportunity_score + score_add),
        tier_a_opportunity_score=min(99.0, strategy.tier_a_opportunity_score + score_add),
        tier_b_opportunity_score=min(98.0, strategy.tier_b_opportunity_score + score_add),
        tier_c_opportunity_score=min(96.0, strategy.tier_c_opportunity_score + score_add),
        tier_a_risk_multiplier=strategy.tier_a_risk_multiplier * risk_scale,
        tier_b_risk_multiplier=strategy.tier_b_risk_multiplier * risk_scale,
        tier_c_risk_multiplier=strategy.tier_c_risk_multiplier * risk_scale,
        max_entries_per_run=entry_cap,
        max_correlated_symbol_side_accounts=correlation_cap,
    )


def min_positive(value: float, cap: float) -> float:
    if value <= 0:
        return cap
    return min(value, cap)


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
        "created_by": intent.created_by,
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
        "max_correlated_accounts": intent.max_correlated_accounts,
        "reason": intent.reason,
    }


def _account_summary(
    runtime: PaperAccountRuntime,
    last_prices: dict[str, float],
) -> dict:
    unrealized = runtime.portfolio.unrealized_pnl(last_prices)
    net_pnl = runtime.portfolio.equity + unrealized - runtime.portfolio.starting_equity
    return {
        "account_id": runtime.account_id,
        "variant_name": runtime.variant_name,
        "equity": runtime.portfolio.equity,
        "starting_equity": runtime.portfolio.starting_equity,
        "realized_pnl": runtime.portfolio.realized_pnl,
        "unrealized_pnl": unrealized,
        "net_pnl": net_pnl,
        "fees_paid": runtime.portfolio.fees_paid,
        "decisions": runtime.decisions,
        "allowed": runtime.allowed,
        "rejected": runtime.rejected,
        "orders": len(runtime.broker.orders),
        "closed_trades": len(runtime.broker.closed_trades),
        "partial_closes": len(runtime.broker.partial_closes),
    }


def _sentiment_to_log(snapshot) -> dict | None:
    if snapshot is None:
        return None
    return asdict(snapshot)


def _derivatives_to_log(snapshot) -> dict | None:
    if snapshot is None:
        return None
    return derivatives_snapshot_to_log(snapshot)


def _coin_type_to_log(snapshot) -> dict | None:
    if snapshot is None:
        return None
    return asdict(snapshot)


def _psychology_to_log(snapshot) -> dict | None:
    if snapshot is None:
        return None
    return asdict(snapshot)


def _event_to_log(snapshot) -> dict | None:
    if snapshot is None:
        return None
    return asdict(snapshot)


def _regime_to_log(snapshot) -> dict | None:
    if snapshot is None:
        return None
    return asdict(snapshot)


def _allocation_to_log(snapshot) -> dict | None:
    if snapshot is None:
        return None
    return asdict(snapshot)


def _submit_live_reduce_close(
    live_broker,
    trade: dict,
    reason: str,
    timestamp: float,
):
    symbol = str(trade.get("symbol") or "")
    side = str(trade.get("side") or "")
    quantity = float(trade.get("quantity") or 0.0)
    close_side = "SELL" if side == PositionSide.LONG.value else "BUY"
    try:
        return live_broker.close_position_market(
            symbol=symbol,
            side=close_side,
            quantity=quantity,
            reason=reason,
            timestamp=timestamp,
        )
    except Exception as exc:  # noqa: BLE001 - log and keep strategy loop alive
        return {
            "error": str(exc),
            "mode": "live_auto_close",
            "dry_run": False,
            "placed": False,
            "symbol": symbol,
            "side": close_side,
            "quantity": quantity,
            "reason": reason,
        }


def _live_execution_to_log(report) -> dict | None:
    if report is None:
        return None
    if isinstance(report, dict):
        return report
    if not isinstance(report, LiveExecutionReport):
        return {"raw": str(report)}

    def order_result_to_log(result) -> dict | None:
        if result is None:
            return None
        return {
            "request": result.request.params(),
            "order": {
                "order_id": result.order.order_id,
                "symbol": result.order.symbol,
                "side": result.order.side.value,
                "type": result.order.order_type.value,
                "quantity": result.order.quantity,
                "price": result.order.price,
                "status": result.order.status,
            },
            "response": result.response,
        }

    return {
        "placed": report.placed,
        "dry_run": report.dry_run,
        "blocked": report.blocked,
        "reason": report.reason,
        "guard": None
        if report.guard is None
        else {
            "allowed": report.guard.allowed,
            "reason": report.guard.reason,
        },
        "entry": order_result_to_log(report.entry),
        "protective_orders": [
            order_result_to_log(order) for order in report.protective_orders
        ],
        "emergency_close": order_result_to_log(report.emergency_close),
    }


def _psychology_context_from_features(
    features,
    regime_context: MarketRegimeContext | None,
) -> MarketPsychologyContext:
    raw = features.raw or {}
    return MarketPsychologyContext(
        open_price=float(raw.get("open_price", features.mid_price)),
        high_price=float(raw.get("high_price", features.mid_price)),
        low_price=float(raw.get("low_price", features.mid_price)),
        close_price=float(raw.get("close_price", features.mid_price)),
        quote_volume=float(raw.get("quote_volume", 0.0)),
        avg_quote_volume=float(raw.get("avg_quote_volume", 0.0)),
        recent_high=float(raw.get("prior_recent_high", raw.get("recent_high", 0.0))),
        recent_low=float(raw.get("prior_recent_low", raw.get("recent_low", 0.0))),
        market_breadth_score=(
            0.0 if regime_context is None else regime_context.breadth_score
        ),
        market_return=0.0 if regime_context is None else regime_context.weighted_return,
    )


def _context_symbols(symbols: list[str]) -> list[str]:
    merged = list(symbols)
    existing = {symbol.upper() for symbol in merged}
    for symbol in REGIME_MAJOR_SYMBOLS:
        if symbol not in existing:
            merged.append(symbol)
            existing.add(symbol)
    return merged


def _regime_context_from_features(features_list) -> MarketRegimeContext:
    features = [item for item in features_list if item is not None]
    if not features:
        return MarketRegimeContext()
    major_features = [
        item for item in features if item.symbol.upper() in REGIME_MAJOR_SYMBOLS
    ]
    positive = sum(1 for item in features if item.return_10 > 0)
    avg_return = sum(item.return_10 for item in features) / len(features)
    positive_ratio = positive / len(features)
    breadth_score = max(
        -1.0,
        min(1.0, (avg_return / 0.035) * 0.60 + ((positive_ratio - 0.5) * 2.0) * 0.40),
    )
    avg_efficiency = sum(item.trend_quality for item in features) / len(features)
    turbulence = sum(item.whipsaw_score for item in features) / len(features)
    trap_ratio = sum(
        1
        for item in features
        if item.whipsaw_score > 0.62
        and (
            item.range_position >= 0.88
            or item.range_position <= 0.12
        )
    ) / len(features)
    avg_drawdown = sum(max(0.0, -item.return_10) for item in features) / len(features)
    major_return = 0.0
    major_positive_ratio = 0.5
    major_breadth_score = 0.0
    if major_features:
        major_positive = sum(1 for item in major_features if item.return_10 > 0)
        major_return = sum(item.return_10 for item in major_features) / len(
            major_features
        )
        major_positive_ratio = major_positive / len(major_features)
        major_breadth_score = max(
            -1.0,
            min(
                1.0,
                (major_return / 0.020) * 0.70
                + ((major_positive_ratio - 0.5) * 2.0) * 0.30,
            ),
        )
    return MarketRegimeContext(
        timestamp=features[-1].timestamp,
        symbols=len(features),
        breadth_score=breadth_score,
        positive_ratio=positive_ratio,
        weighted_return=avg_return,
        major_breadth_score=major_breadth_score,
        major_positive_ratio=major_positive_ratio,
        major_weighted_return=major_return,
        avg_efficiency=avg_efficiency,
        turbulence_score=max(0.0, min(1.0, turbulence)),
        trap_ratio=trap_ratio,
        avg_drawdown=max(0.0, min(1.0, avg_drawdown * 4.0)),
    )


def _cached_derivatives_snapshot(
    config,
    collector: BinanceDerivativesMetricsCollector,
    cache: dict[str, tuple[float, object]],
    symbol: str,
    timestamp: float,
):
    cached = cache.get(symbol)
    if cached and timestamp - cached[0] < config.derivatives.refresh_seconds:
        return cached[1]
    snapshot = collector.snapshot(
        symbol,
        period=config.derivatives.period,
        limit=config.derivatives.limit,
    )
    cache[symbol] = (timestamp, snapshot)
    return snapshot


def _live_account_equity(account: LiveAccountSnapshot) -> float:
    total_wallet = max(0.0, float(account.total_wallet_balance or 0.0))
    usdt_wallet = max(0.0, float(account.usdt_wallet_balance or 0.0))
    if total_wallet > 0 and usdt_wallet > 0:
        return min(total_wallet, usdt_wallet)
    for value in (
        total_wallet,
        usdt_wallet,
        float(account.available_balance or 0.0),
        float(account.usdt_available_balance or 0.0),
    ):
        if value > 0:
            return value
    return 0.0


def _live_risk_portfolio_snapshot(
    base: PortfolioState,
    account: LiveAccountSnapshot,
    timestamp: float,
) -> PortfolioState:
    equity = _live_account_equity(account) or base.equity
    starting_equity = base.starting_equity
    if equity > 0 and (starting_equity <= 0 or starting_equity > equity * 1.25):
        starting_equity = equity
    positions: dict[str, Position] = {}
    for row in account.open_positions:
        position = _live_position_from_account_row(row, base, timestamp)
        if position is not None:
            positions[position.symbol] = position
    return PortfolioState(
        starting_equity=starting_equity,
        equity=equity,
        realized_pnl=base.realized_pnl,
        fees_paid=base.fees_paid,
        positions=positions,
        corr_matrix=base.corr_matrix,
        recent_trade_results=list(base.recent_trade_results),
        cooldown_until=base.cooldown_until,
    )


def _live_position_from_account_row(
    row: dict,
    base: PortfolioState,
    timestamp: float,
) -> Position | None:
    quantity = abs(_float_or_zero(row.get("positionAmt")))
    if quantity <= 0:
        return None
    symbol = str(row.get("symbol", "")).upper()
    if not symbol:
        return None
    entry_price = _float_or_zero(row.get("entryPrice"))
    if entry_price <= 0:
        entry_price = _float_or_zero(row.get("markPrice"))
    if entry_price <= 0:
        return None
    position_side = str(row.get("positionSide", "")).upper()
    raw_amount = _float_or_zero(row.get("positionAmt"))
    side = (
        PositionSide.SHORT
        if position_side == "SHORT" or raw_amount < 0
        else PositionSide.LONG
    )
    existing = base.positions.get(symbol)
    leverage = int(_float_or_zero(row.get("leverage")) or 1)
    initial_risk_per_unit = (
        existing.initial_risk_per_unit
        if existing is not None and existing.initial_risk_per_unit > 0
        else max(entry_price * 0.01, 1e-12)
    )
    return Position(
        symbol=symbol,
        side=side,
        quantity=quantity,
        initial_quantity=(
            existing.initial_quantity
            if existing is not None and existing.initial_quantity > 0
            else quantity
        ),
        entry_price=entry_price,
        leverage=max(leverage, 1),
        opened_at=existing.opened_at if existing is not None else timestamp,
        stop_loss=existing.stop_loss if existing is not None else entry_price,
        take_profit=existing.take_profit if existing is not None else entry_price,
        max_hold_seconds=existing.max_hold_seconds if existing is not None else 0,
        initial_risk_per_unit=initial_risk_per_unit,
        breakeven_after_r=existing.breakeven_after_r if existing is not None else 0.0,
        breakeven_buffer_pct=(
            existing.breakeven_buffer_pct if existing is not None else 0.0
        ),
        trailing_after_r=existing.trailing_after_r if existing is not None else 0.0,
        trailing_distance_r=(
            existing.trailing_distance_r if existing is not None else 1.0
        ),
        exit_if_no_profit_after_seconds=(
            existing.exit_if_no_profit_after_seconds if existing is not None else 0
        ),
        no_profit_buffer_pct=(
            existing.no_profit_buffer_pct if existing is not None else 0.0
        ),
        progress_check_seconds=(
            existing.progress_check_seconds if existing is not None else 0
        ),
        min_progress_r=existing.min_progress_r if existing is not None else 0.0,
        first_take_profit_r=(
            existing.first_take_profit_r if existing is not None else 0.0
        ),
        first_take_profit_fraction=(
            existing.first_take_profit_fraction if existing is not None else 0.0
        ),
        second_take_profit_r=(
            existing.second_take_profit_r if existing is not None else 0.0
        ),
        second_take_profit_fraction=(
            existing.second_take_profit_fraction if existing is not None else 0.0
        ),
        first_take_profit_done=(
            existing.first_take_profit_done if existing is not None else False
        ),
        second_take_profit_done=(
            existing.second_take_profit_done if existing is not None else False
        ),
        best_price=existing.best_price if existing is not None else entry_price,
        last_funding_at=existing.last_funding_at if existing is not None else 0.0,
    )


def _float_or_zero(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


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


def _multi_account_exposure_decision(
    intent: TradeIntent,
    runtime: PaperAccountRuntime,
    runtimes: list[PaperAccountRuntime],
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

    symbol_mark_to_market_pnl = (
        _cross_account_symbol_realized_pnl(runtimes, intent.symbol)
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
    runtimes: list[PaperAccountRuntime],
    symbol: str,
) -> float:
    total = 0.0
    for runtime in runtimes:
        broker = getattr(runtime, "broker", None)
        for trade in getattr(broker, "closed_trades", []) or []:
            if trade.get("symbol") == symbol:
                total += float(trade.get("pnl", 0.0) or 0.0) - float(
                    trade.get("fee", 0.0) or 0.0
                )
        for trade in getattr(broker, "partial_closes", []) or []:
            if trade.get("symbol") == symbol:
                total += float(trade.get("pnl", 0.0) or 0.0) - float(
                    trade.get("fee", 0.0) or 0.0
                )
    return total


def _cross_account_symbol_unrealized_pnl(
    runtimes: list[PaperAccountRuntime],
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
    runtime: PaperAccountRuntime,
    runtimes: list[PaperAccountRuntime],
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
    runtimes: list[PaperAccountRuntime],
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


def resolve_symbols_and_exchanges(config) -> tuple[list[str], dict[str, list[str]]]:
    if not config.universe.enabled:
        return config.symbols, {}

    selector = VolatilityUniverseSelector(config.universe)
    candidates = selector.select(limit=config.universe.candidate_pool_size)
    if not candidates:
        print("dynamic universe returned no candidates; falling back to configured symbols")
        return config.symbols, {}

    poller = RealMarketPoller(config.data_exchanges)
    selected = []
    exchange_overrides: dict[str, list[str]] = {}
    print("selected high-volatility symbols:")
    for candidate in candidates:
        result = poller.poll([candidate.symbol])
        sources = sorted({snapshot.exchange.upper() for snapshot in result.snapshots})
        if config.base_exchange.upper() not in sources:
            continue
        if len(sources) < config.universe.min_data_sources:
            continue

        selected.append(candidate)
        exchange_overrides[candidate.symbol] = sources
        print(
            f"  {candidate.symbol} change={candidate.change_pct:.2f}% "
            f"quote_volume={candidate.quote_volume:.0f} score={candidate.score:.2f} "
            f"sources={','.join(sources)}"
        )
        if len(selected) >= config.universe.top_n:
            break

    if not selected:
        print("no high-volatility symbols passed coverage checks; falling back to configured symbols")
        return config.symbols, {}
    return [candidate.symbol for candidate in selected], exchange_overrides


def scan_universe(config_path: str) -> None:
    config = load_config(config_path)
    selector = VolatilityUniverseSelector(config.universe)
    candidates = selector.select()
    for rank, candidate in enumerate(candidates, start=1):
        print(
            f"{rank}. {candidate.symbol} "
            f"change={candidate.change_pct:.2f}% "
            f"quote_volume={candidate.quote_volume:.0f} "
            f"score={candidate.score:.2f}"
        )


def backtest_binance(
    config_path: str,
    raw_symbols: str,
    days: int,
    interval: str,
    accounts: int,
    model_name: str,
    model_path: str,
    log_path: str,
) -> None:
    config = load_config(config_path)
    symbols = _resolve_backtest_symbols(config, raw_symbols)
    variants = build_strategy_variants(config.strategy, accounts)
    print(
        "running Binance historical backtest "
        f"days={days} interval={interval} symbols={','.join(symbols)} "
        f"accounts={len(variants)} model={model_name}"
    )
    result = run_binance_backtest(
        config=config,
        symbols=symbols,
        variants=variants,
        days=days,
        interval=interval,
        log_path=log_path,
        model_name=model_name,
        model_path=model_path or None,
    )
    print(f"bars={result['bars']} skipped={result['skipped']}")
    for account in sorted(
        result["accounts"],
        key=lambda item: item["net_pnl"],
        reverse=True,
    ):
        print(
            f"{account['account_id']} {account['variant_name']} "
            f"equity={account['equity']:.2f} net_pnl={account['net_pnl']:.2f} "
            f"orders={account['orders']} long={account['long_orders']} "
            f"short={account['short_orders']} win_rate={account['win_rate']:.2%} "
            f"profit_factor={account['profit_factor']:.2f} "
            f"max_dd={account['max_drawdown_pct']:.2%} fees={account['fees_paid']:.2f}"
        )
    print(f"log={log_path}")


def validate_binance(
    config_path: str,
    raw_symbols: str,
    days: int,
    validation_days: int,
    folds: int,
    interval: str,
    accounts: int,
    gate: str,
    model_name: str,
    model_path: str,
    log_path: str,
) -> None:
    config = load_config(config_path)
    symbols = _resolve_backtest_symbols(config, raw_symbols)
    variants = build_strategy_variants(config.strategy, accounts)
    print(
        "running Binance walk-forward validation "
        f"days={days} validation_days={validation_days} folds={folds} "
        f"interval={interval} symbols={','.join(symbols)} "
        f"accounts={len(variants)} "
        f"model={model_name} "
        f"gate={gate} "
        f"fee={config.simulation.fee_rate:.5f} "
        f"slippage={config.simulation.slippage_rate:.5f}"
    )
    if config.derivatives.enabled:
        if config.derivatives.history_enabled:
            print(
                "note=historical derivatives replay enabled "
                f"provider={config.derivatives.history_provider}"
            )
        else:
            print(
                "note=derivatives filter is enabled for real-time paper trading; "
                "candle validation does not replay historical derivatives metrics yet"
            )
    result = run_walk_forward_validation(
        config=config,
        symbols=symbols,
        variants=variants,
        days=days,
        interval=interval,
        validation_days=validation_days,
        folds=folds,
        log_path=log_path,
        gate_name=gate,
        model_name=model_name,
        model_path=model_path or None,
    )
    print(
        "gate="
        + ",".join(f"{key}={value}" for key, value in result["gate"].items())
    )
    for account in result["accounts"]:
        status = "PASS" if account["passed"] else "FAIL"
        print(
            f"{status} score={account['score']:.2f} "
            f"{account['variant_name']} net_pnl={account['net_pnl']:.2f} "
            f"windows={account['positive_windows']}/{account['windows']} "
            f"orders={account['orders']} long={account['long_orders']} "
            f"short={account['short_orders']} "
            f"win_rate={account.get('win_rate', 0.0):.1%} "
            f"profit_factor={account['profit_factor']:.2f} "
            f"max_dd={account['max_drawdown_pct']:.2%} "
            f"max_symbol_contrib={account['max_symbol_profit_contribution']:.2%} "
            f"fees={account['fees_paid']:.2f}"
        )
        candidates = account.get("signal_candidates", 0)
        reject_stages = account.get("reject_stages", {})
        if candidates or reject_stages:
            blocked = sum(reject_stages.values())
            top = sorted(
                reject_stages.items(), key=lambda kv: kv[1], reverse=True
            )
            hist = ", ".join(f"{stage}={count}" for stage, count in top)
            print(
                f"     gate-funnel: model_wanted_trade={candidates} "
                f"blocked_by_gates={blocked} filled={account['orders']} | {hist}"
            )
    oos = result.get("oos_selection", {})
    print("--- out-of-sample selection (research gate, anti-overfitting) ---")
    if not oos.get("selectable", False):
        print(f"OOS n/a: {oos.get('reason', 'unavailable')}")
    else:
        status = "PASS" if oos["passed"] else "FAIL"
        print(
            f"{status} selected={oos['selected_variant']} "
            f"trials={oos['n_trials']} is_windows={oos['is_windows']} "
            f"oos_windows={oos['oos_windows']} oos_orders={oos['oos_orders']} "
            f"oos_net_pnl={oos['oos_net_pnl']:.2f} "
            f"oos_pf={oos['oos_profit_factor']:.2f} "
            f"oos_sharpe={oos['oos_sharpe']:.3f} "
            f"deflated_sharpe={oos['deflated_sharpe']:.3f}"
            f"(>={oos['min_deflated_sharpe']:.2f}) "
            f"p_value={oos['p_value']:.3f}(<={oos['max_p_value']:.2f})"
        )
    errors = [fold for fold in result["folds"] if fold.get("error")]
    if errors:
        print(f"fold_errors={len(errors)}")
        for fold in errors:
            print(f"  fold={fold['fold']} error={fold['error']}")
    print(f"log={log_path}")


def scan_derivatives(
    raw_symbols: str,
    period: str,
    limit: int,
    log_path: str,
) -> None:
    symbols = [
        symbol.strip().upper()
        for symbol in raw_symbols.split(",")
        if symbol.strip()
    ]
    collector = BinanceDerivativesMetricsCollector()
    snapshots = collector.snapshots(symbols, period=period, limit=limit)
    rows = [derivatives_snapshot_to_log(snapshot) for snapshot in snapshots]
    for row in rows:
        print(
            f"{row['symbol']} oi={_fmt_metric(row['open_interest'])} "
            f"oi_chg={_fmt_pct(row['open_interest_change_pct'])} "
            f"funding={_fmt_pct(row['funding_rate'])} "
            f"global_lsr={_fmt_metric(row['global_long_short_ratio'])} "
            f"top_acct={_fmt_metric(row['top_trader_account_ratio'])} "
            f"top_pos={_fmt_metric(row['top_trader_position_ratio'])} "
            f"taker={_fmt_metric(row['taker_buy_sell_ratio'])} "
            f"errors={len(row['errors'])}"
        )
    if log_path:
        log_file = Path(log_path)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"log={log_file}")


def check_live_account(env_path: str, kill_switch_path: str) -> None:
    broker = LiveBroker.from_env(
        env_path=env_path,
        kill_switch_path=kill_switch_path or None,
    )
    account = broker.account_snapshot()
    guard = broker.guard.evaluate(account)
    env = load_live_env(env_path)
    print("Binance Futures live account read-only check")
    print(f"env={env_path}")
    print(f"live_enabled={env.get('BITCHANGE_LIVE_TRADING_ENABLED', '')}")
    print(f"live_confirm={env.get('BITCHANGE_LIVE_CONFIRM_ACCOUNT', '')}")
    print(f"kill_switch={broker.guard.kill_switch_path}")
    print(f"kill_switch_active={broker.guard.kill_switch_path.exists()}")
    print(f"guard_allowed={guard.allowed}")
    print(f"guard_reason={guard.reason}")
    print(f"can_trade={account.can_trade}")
    print(f"total_wallet_balance={account.total_wallet_balance:.8f}")
    print(f"available_balance={account.available_balance:.8f}")
    print(f"usdt_wallet_balance={account.usdt_wallet_balance:.8f}")
    print(f"usdt_available_balance={account.usdt_available_balance:.8f}")
    print(f"multi_assets_margin={account.multi_assets_margin}")
    print(f"open_positions={len(account.open_positions)}")
    for position in account.open_positions:
        print(
            "position "
            f"symbol={position.get('symbol')} "
            f"amt={position.get('positionAmt')} "
            f"entry={position.get('entryPrice')} "
            f"unrealized={position.get('unRealizedProfit')} "
            f"leverage={position.get('leverage')} "
            f"margin={position.get('marginType')}"
        )


def live_kill_switch(
    action: str,
    env_path: str,
    kill_switch_path: str,
    reason: str,
) -> None:
    guard = LiveTradingGuard.from_env(
        env_path=env_path,
        kill_switch_path=kill_switch_path or None,
    )
    if action == "engage":
        path = guard.engage(reason)
        print(f"kill_switch_active=True path={path}")
    elif action == "clear":
        guard.clear()
        print(f"kill_switch_active={guard.kill_switch_path.exists()} path={guard.kill_switch_path}")
    else:
        print(f"kill_switch_active={guard.kill_switch_path.exists()} path={guard.kill_switch_path}")


def _fmt_metric(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.4g}"


def _fmt_pct(value) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.3f}%"


def _resolve_backtest_symbols(config, raw_symbols: str) -> list[str]:
    symbols = [
        symbol.strip().upper()
        for symbol in raw_symbols.split(",")
        if symbol.strip()
    ]
    if symbols:
        return symbols

    if config.universe.enabled:
        selector = VolatilityUniverseSelector(config.universe)
        candidates = selector.select(limit=config.universe.top_n)
        if candidates:
            return [candidate.symbol for candidate in candidates]

    return config.symbols


if __name__ == "__main__":
    main()
