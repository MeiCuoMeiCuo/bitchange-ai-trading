# Security Policy

This project can read exchange account credentials for live Binance Futures operations.

## Credentials

- Never commit `.env`, `.env.*.local`, API keys, API secrets, tokens, or account exports.
- Use `.env.live.example` as the template and keep the real `.env.live.local` only on your machine.
- Prefer read-only API keys for account checks and restrict trading keys by IP when your exchange supports it.
- Rotate any key that was ever exposed in logs, screenshots, prompts, or a repository commit.

## Live trading safety

Live order placement is blocked unless both `BITCHANGE_LIVE_TRADING_ENABLED=true` and
`BITCHANGE_LIVE_CONFIRM_ACCOUNT=true` are set. New entries are also blocked when the
configured kill-switch file exists.

This repository is research software, not financial advice. Test with paper trading and
small controlled deployments before considering any live use.
