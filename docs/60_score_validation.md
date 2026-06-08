# Bitchange 60-Point Validation Gate

This document defines the promotion gate for moving a strategy from ad hoc paper trading to a serious paper-trading candidate.

## Current Gate

A strategy must pass rolling out-of-sample validation before it is considered for multi-day paper trading.

- Data source: Binance USDT perpetual futures historical candles.
- Execution model: fee plus adverse slippage on both entry and exit.
- Default fee: 0.04% per fill.
- Default slippage: 0.05% per fill.
- Validation windows: 4 requested windows of 7 days each.
- Minimum valid windows: 3.
- Minimum trades: 3.
- Minimum positive-window rate: 60%.
- Minimum profit factor: 1.25.
- Maximum drawdown: 3%.

This gate does not approve live trading. It only approves the strategy for longer paper trading.

## Latest Validation

### BILL / TRUMP / 1000PEPE

Command:

```bash
PYTHONPATH=src python3 -m bitchange.cli validate-binance \
  --config configs/real_paper_loose_control_candidate.toml \
  --symbols BILLUSDT,TRUMPUSDT,1000PEPEUSDT \
  --days 30 \
  --validation-days 7 \
  --folds 4 \
  --interval 5m \
  --accounts 10
```

Result:

- Best strategy: `runner_small_partials`
- Net PnL: +33.02U
- Valid windows: 3
- Positive windows: 2
- Orders: 6
- Profit factor: 42.93
- Max drawdown: 0.81%
- Caveat: one older fold was unavailable because `BILLUSDT` did not have enough historical candles.

### Dynamic High-Volatility Top 10

Command:

```bash
PYTHONPATH=src python3 -m bitchange.cli validate-binance \
  --config configs/real_paper_loose_control_candidate.toml \
  --days 30 \
  --validation-days 7 \
  --folds 4 \
  --interval 5m \
  --accounts 10
```

Result:

- Best strategy by score: `crypto_guard_base` / `loose_control`
- Net PnL: +38.75U
- Valid windows: 3
- Positive windows: 2
- Orders: 12
- Profit factor: 4.15
- Max drawdown: 1.69%
- Caveat: one older fold was unavailable because `BILLUSDT` did not have enough historical candles.

## Promotion Status

The current strategy set is promoted only to the next paper-trading stage.

It is not approved for live trading because:

- The common history for several high-volatility symbols is still too short.
- The validation uses candle data, not full order-book replay.
- Liquidation data and external heatmap data are not yet part of the historical model.
- The strategy has not yet survived 3-7 continuous days of paper trading.

## Next Required Step

Run the promoted candidate in real-time paper trading for at least 3 days with:

- `configs/real_paper_loose_control_candidate.toml`
- high-volatility dynamic universe enabled
- fee and slippage assumptions retained
- no live trading until the paper log clears the same drawdown and profit-factor constraints
