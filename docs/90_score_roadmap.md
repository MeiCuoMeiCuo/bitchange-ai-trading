# Bitchange 90-Point Construction Roadmap

This document tracks the gap between the current research-grade paper system and a live-trading gray release candidate.

## 90-Point Definition

A 90-point system is not a promise of profit. It means the system has enough data coverage, validation discipline, execution realism, and operational safety to justify a small, tightly limited live-trading gray release.

## New 90 Gate

`validate-binance --gate 90` now applies the live-candidate gate:

- Valid rolling windows: at least 8.
- Trades: at least 50.
- Positive-window rate: at least 70%.
- Profit factor: at least 1.50 after fees and adverse slippage.
- Max drawdown: at most 5%.
- Max single-symbol profit contribution: at most 35%.

The single-symbol contribution check prevents a strategy from passing because one coin had an exceptional move.

## Derivatives Data Added

The system now has a first public Binance derivatives metrics collector.

Command:

```bash
PYTHONPATH=src python3 -m bitchange.cli scan-derivatives \
  --symbols BTCUSDT,ETHUSDT,BILLUSDT \
  --period 5m \
  --limit 30
```

Metrics:

- Open interest.
- Open interest change over the requested window.
- Funding rate.
- Global long/short ratio.
- Top-trader account long/short ratio.
- Top-trader position long/short ratio.
- Taker buy/sell volume ratio.
- Liquidation WebSocket stream URL.

Latest smoke result:

- `BTCUSDT`: metrics available, no errors.
- `ETHUSDT`: metrics available, no errors.
- `BILLUSDT`: metrics available, no errors.

Log:

- `runs/derivatives_snapshot_20260521_173559.jsonl`

## Derivatives Filter Added

The real-time paper loops now use derivatives metrics when `[derivatives].enabled = true`.

The filter can block entries when:

- Taker buy/sell flow does not support the trade direction.
- Funding plus long/short ratios show crowded longs.
- Funding plus long/short ratios show crowded shorts and squeeze risk.
- Price is trending while open interest is contracting, suggesting closeout/liquidation flow rather than healthy trend.
- A late breakout lacks open-interest expansion.

Important caveat:

- Historical candle validation prints a warning when derivatives filtering is enabled, because the current candle backtest does not yet replay historical derivatives metrics.
- Therefore derivatives filtering is active in real-time paper trading first; event-level historical replay remains a separate P1/P2 task.

## Market Psychology Filter Added

The strategy now has a replayable market-psychology layer for high-volatility crypto contracts.

The filter does not claim to know a market maker's intent. It turns common "dealer-like" traps into measurable proxies:

- Late chase: price has already moved strongly into the top or bottom of its recent range.
- Wick rejection: the current candle leaves a large adverse wick.
- Stop hunt: price sweeps the recent high or low, then closes back inside the prior range.
- Volume trap: wick or sweep happens on a quote-volume spike.
- Chop trap: trend quality is low while whipsaw is high.
- Broad market resistance: the selected high-volatility universe is moving against the trade direction.

Latest 1-year high-volatility walk-forward result after adding this layer and scoring the universe by volatility plus tradability:

- Total net PnL: `+4704.88U`.
- Positive folds: `9/13`.
- Orders: `20717`.
- Fees: `6973.53U`.
- Best account: `strict_trend`, `+977.45U`, positive windows `9/13`, profit factor `1.30`.
- 90 gate: still fails because drawdown remains too high and profit factor remains below `1.50`.

Log:

- `runs/optimized_tradability_1y_10acct_latest.json`

Report:

- `runs/optimized_tradability_1y_10acct_report_latest.md`

## P0 Market Regime And Account Allocator

The next P0 iteration added two replayable controls:

- Market-regime guard: fuses cross-symbol breadth, direction pressure, volatility/chop, wick-trap ratio, and drawdown pressure before allowing entries.
- Variant allocator: reduces risk or blocks weak account variants when their recent closed and partial trades show poor edge.

The high-volatility universe ranking keeps the tradability-aware model: quote-volume liquidity, realized volatility, intraperiod range, directional opportunity, trend efficiency, and penalties for collapse/chop.

Fair same-day A/B result using the current candidate pool and the same 13 walk-forward folds:

| Setup | Net PnL | Positive Folds | Orders | Fees |
|---|---:|---:|---:|---:|
| P0 disabled baseline | `+1542.80U` | `10/13` | `18564` | `6006.10U` |
| P0 enabled | `+2357.70U` | `8/13` | `14086` | `4439.54U` |

Delta:

- Net PnL improved by `+814.90U` (`+52.8%` vs the same-day baseline).
- Orders decreased by `4478` (`-24.1%`).
- Fees decreased by `1566.57U` (`-26.1%`).

Interpretation:

- P0 helps by cutting weaker entries and reducing fee drag.
- It sacrifices window consistency: positive folds dropped from `10/13` to `8/13`.
- It still fails the 90 gate because drawdown and profit factor are not yet live-candidate quality.
- The prior `+4704.88U` run used a slightly different current candidate pool; it remains useful as a best historical run, but it is not the fair baseline for this P0 A/B.

Logs:

- `runs/p0_safe_default_1y_10acct_latest.json`
- `runs/p0_safe_default_1y_10acct_report_latest.md`
- `runs/p0_regime_allocator_1y_10acct_latest.json`
- `runs/p0_regime_allocator_1y_10acct_report_latest.md`

## Historical Derivatives Replay And Meta-Label Model

The system now has a replay path for derivatives features inside candle backtests.

Implemented:

- Binance historical replay for recent public futures data: OI, global long/short, top-trader ratios, taker buy/sell, and funding.
- Coinalyze replay adapter for longer OI, funding, liquidation, and long/short history when `COINALYZE_API_KEY` is available.
- Backtests can now attach `derivatives_history` coverage metadata to summaries.
- Opportunity scoring now uses liquidation imbalance when available.
- Meta-label features now include OI change, funding, long/short crowding, taker flow, liquidation imbalance, and liquidation pressure.
- The meta model loader refuses models whose training `promotion_gate.promotable=false`.

Current public-data candidate:

- Symbols: `1000PEPEUSDT`, `1000BONKUSDT`, `WIFUSDT`, `FARTCOINUSDT`, `PUMPUSDT`.
- Provider: Binance public historical derivatives.
- Coverage: `5` symbols, `2500` derivative points.
- Training rows: `3122`.
- Positive rate: `35.68%`.
- Validation AUC: `0.471`.
- Promotion: `false`.
- Reasons: AUC below `0.53`, precision not better than base rate, coverage below `3%`.

Interpretation:

- The replay plumbing is useful and should stay.
- This 29-day public Binance sample is not enough to promote a meta-label model.
- The next meaningful step is one-year Coinalyze/CoinGlass-grade replay, especially liquidation and OI history, then walk-forward retraining.

Artifacts:

- `models/meta_model_derivatives_candidate.json`
- `runs/derivatives_history_smoke_backtest.jsonl`

## Previous 90 Gate Result

Command:

```bash
PYTHONPATH=src python3 -m bitchange.cli validate-binance \
  --config configs/real_paper_loose_control_candidate.toml \
  --days 30 \
  --validation-days 7 \
  --folds 4 \
  --interval 5m \
  --accounts 10 \
  --gate 90
```

Result:

- No strategy passed the 90 gate.
- Best score: `runner_small_partials`, score `82.37`.
- Net PnL: `+35.18U`.
- Valid windows: `3`, below the 90 gate requirement of `8`.
- Orders: `12`, below the 90 gate requirement of `50`.
- Max single-symbol contribution: `36.37%`, slightly above the 90 gate maximum of `35%`.

Log:

- `runs/validation_top10_30d_4x7d_gate90_20260521_173618.jsonl`

## Remaining Work

### P0: Market State And Allocation Controls

Current status: implemented for candle backtests and real-time paper loops.

Done:

- Add cross-symbol market-regime context to backtests.
- Add cross-symbol market-regime context to real-time single-account and multi-account paper loops.
- Block or reduce entries under broad adverse/choppy/trap-like conditions.
- Reduce or block account variants when their recent realized edge deteriorates.
- Preserve strong clean signal bypasses to avoid over-filtering true breakouts.

Remaining:

- Tune regime thresholds by fold instead of fixed hand-picked values.
- Add richer historical derivatives/liquidation data to regime state.
- Improve fold consistency without giving back the fee reduction.

### P1: Feed Derivatives Metrics Into Strategy

Current status: implemented for real-time paper trading and partially replayable in candle backtests.

Done:

- Block longs when funding/crowding is too long-heavy.
- Block shorts when shorts are crowded and squeeze risk is high.
- Prefer breakouts with rising OI and taker flow aligned.
- Detect OI down + high volume as closeout/liquidation flow rather than healthy trend.
- Replay recent Binance derivatives history in candle backtests.
- Replay longer Coinalyze derivatives history when an API key is configured.
- Add liquidation imbalance to scoring and meta-label features.

Remaining:

- Add parameter search for derivatives thresholds.
- Add CoinGlass liquidation heatmap / price-cluster distance features.
- Run one-year walk-forward with paid/API-key historical derivatives coverage.

### P2: Event-Level Market Data

Current status: backtest uses candles, not full event replay.

Needed:

- WebSocket ingestion for depth, aggTrade, markPrice, and forceOrder.
- Local order book maintenance.
- Event recorder to save replayable market data.
- Event-level paper execution with latency and partial fills.

### P3: Longer Validation

Current status: high-volatility new listings often have limited shared history.

Needed:

- Use per-symbol lifecycle windows instead of requiring all symbols to share identical history.
- Validate at least 8 rolling windows.
- Require at least 50 trades for live-candidate scoring.

### P4: Third-Party Liquidation Heatmap

Current status: Binance liquidation stream URL is available, but historical heatmap data is not integrated.

Needed:

- Add CoinGlass or Coinalyze connector with API-key configuration.
- Store liquidation map/heatmap levels.
- Add distance-to-liquidation-cluster features.

### P5: Operational Safety

Needed before live gray release:

- API key permission checks.
- No-withdrawal enforcement.
- Reduce-only protective closes.
- Kill switch.
- Restart recovery.
- Daily report and alerting.
