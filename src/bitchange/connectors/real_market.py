from __future__ import annotations

from dataclasses import dataclass

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.connectors.bybit_public import BybitPublicClient
from bitchange.connectors.okx_public import OKXPublicClient
from bitchange.core.types import MarketSnapshot


@dataclass(frozen=True)
class PollResult:
    snapshots: list[MarketSnapshot]
    errors: list[str]


class RealMarketPoller:
    def __init__(self, exchanges: list[str]) -> None:
        self.exchanges = [exchange.upper() for exchange in exchanges]
        self.binance = BinanceFuturesPublicClient()
        self.okx = OKXPublicClient()
        self.bybit = BybitPublicClient()

    def poll(
        self,
        symbols: list[str],
        exchange_overrides: dict[str, list[str]] | None = None,
    ) -> PollResult:
        snapshots: list[MarketSnapshot] = []
        errors: list[str] = []

        for symbol in symbols:
            exchanges = (
                [exchange.upper() for exchange in exchange_overrides.get(symbol, [])]
                if exchange_overrides and symbol in exchange_overrides
                else self.exchanges
            )
            for exchange in exchanges:
                try:
                    snapshot = self._poll_exchange(exchange, symbol)
                except Exception as exc:  # noqa: BLE001 - keep paper loop resilient
                    errors.append(f"{exchange}:{symbol}:{exc}")
                    continue
                snapshots.append(snapshot)

        return PollResult(snapshots=snapshots, errors=errors)

    def _poll_exchange(self, exchange: str, symbol: str) -> MarketSnapshot:
        if exchange == "BINANCE":
            return self.binance.get_snapshot(symbol)
        if exchange == "OKX":
            return self.okx.get_snapshot(to_okx_swap_symbol(symbol))
        if exchange == "BYBIT":
            return self.bybit.get_snapshot(symbol)
        raise ValueError(f"Unsupported exchange: {exchange}")


def to_okx_swap_symbol(symbol: str) -> str:
    upper = symbol.upper()
    if upper.endswith("USDT"):
        base = upper[: -len("USDT")]
        return f"{base}-USDT-SWAP"
    raise ValueError(f"Cannot map symbol to OKX USDT swap: {symbol}")
