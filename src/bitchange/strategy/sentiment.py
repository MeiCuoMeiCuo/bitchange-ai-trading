from __future__ import annotations

import time
from dataclasses import replace

from bitchange.connectors.binance_public import BinanceFuturesPublicClient
from bitchange.core.config import SentimentConfig
from bitchange.core.types import SentimentSnapshot, TradeAction, TradeIntent


class MarketSentimentFilter:
    def __init__(
        self,
        config: SentimentConfig,
        binance: BinanceFuturesPublicClient | None = None,
    ) -> None:
        self.config = config
        self.binance = binance or BinanceFuturesPublicClient()
        self._tickers: list[dict] = []
        self._tickers_at = 0.0
        self._snapshot_cache: dict[str, tuple[float, SentimentSnapshot]] = {}

    def apply(self, intent: TradeIntent) -> tuple[TradeIntent, SentimentSnapshot | None]:
        if not self.config.enabled or intent.action == TradeAction.HOLD:
            return intent, None

        snapshot = self.snapshot(intent.symbol)
        if self._should_reject(intent, snapshot):
            direction = "long" if intent.action == TradeAction.OPEN_LONG else "short"
            reason = (
                f"{intent.reason}; sentiment rejected {direction}: "
                f"score={snapshot.score:.3f}, major={snapshot.major_market_score:.3f}, "
                f"symbol_momentum={snapshot.symbol_momentum_score:.3f}, "
                f"funding={snapshot.funding_rate}, long_account={snapshot.long_account}, "
                f"errors={snapshot.errors}"
            )
            return replace(intent, action=TradeAction.HOLD, reason=reason), snapshot

        reason = (
            f"{intent.reason}; sentiment aligned: score={snapshot.score:.3f}, "
            f"major={snapshot.major_market_score:.3f}, "
            f"symbol_momentum={snapshot.symbol_momentum_score:.3f}, "
            f"funding={snapshot.funding_rate}, long_account={snapshot.long_account}"
        )
        return replace(intent, reason=reason), snapshot

    def snapshot(self, symbol: str) -> SentimentSnapshot:
        now = time.time()
        cached = self._snapshot_cache.get(symbol)
        if cached and now - cached[0] < self.config.refresh_seconds:
            return cached[1]

        tickers = self._get_tickers()
        ticker_by_symbol = {
            str(row.get("symbol", "")).upper(): row for row in tickers
        }
        errors: list[str] = []

        market_breadth_score = self._market_breadth_score(tickers)
        major_market_score = self._major_market_score(ticker_by_symbol)
        symbol_momentum_score = self._symbol_momentum_score(symbol, ticker_by_symbol)

        funding_rate = None
        try:
            premium = self.binance.get_premium_index(symbol)
            funding_rate = float(premium.get("lastFundingRate", 0.0))
        except Exception as exc:  # noqa: BLE001 - public data can be sparse
            errors.append(f"funding:{exc}")

        long_short_ratio = None
        long_account = None
        short_account = None
        try:
            rows = self.binance.get_global_long_short_ratio(
                symbol,
                period=self.config.period,
                limit=self.config.limit,
            )
            if rows:
                latest = rows[-1]
                long_short_ratio = float(latest.get("longShortRatio", 0.0))
                long_account = float(latest.get("longAccount", 0.0))
                short_account = float(latest.get("shortAccount", 0.0))
            else:
                errors.append("long_short:empty")
        except Exception as exc:  # noqa: BLE001 - some new contracts lack ratio history
            errors.append(f"long_short:{exc}")

        crowding_score = 0.0
        if long_account is not None and short_account is not None:
            crowding_score = _clamp((long_account - short_account) * 1.5, -1.0, 1.0)
        if funding_rate is not None and self.config.max_abs_funding_rate > 0:
            funding_score = _clamp(
                funding_rate / self.config.max_abs_funding_rate,
                -1.0,
                1.0,
            )
            crowding_score = _clamp(crowding_score * 0.7 + funding_score * 0.3, -1.0, 1.0)

        score = _clamp(
            market_breadth_score * 0.35
            + major_market_score * 0.25
            + symbol_momentum_score * 0.25
            + crowding_score * 0.15,
            -1.0,
            1.0,
        )

        snapshot = SentimentSnapshot(
            symbol=symbol,
            timestamp=now,
            score=score,
            market_breadth_score=market_breadth_score,
            major_market_score=major_market_score,
            symbol_momentum_score=symbol_momentum_score,
            crowding_score=crowding_score,
            funding_rate=funding_rate,
            long_short_ratio=long_short_ratio,
            long_account=long_account,
            short_account=short_account,
            errors=errors,
        )
        self._snapshot_cache[symbol] = (now, snapshot)
        return snapshot

    def _should_reject(self, intent: TradeIntent, snapshot: SentimentSnapshot) -> bool:
        if self.config.require_data and snapshot.errors:
            return True

        strong_enough = intent.confidence >= self.config.strong_signal_confidence
        if intent.action == TradeAction.OPEN_LONG:
            if (
                snapshot.symbol_momentum_score
                < self.config.block_long_symbol_momentum_below
            ):
                return True
            if snapshot.major_market_score < self.config.block_long_major_market_below:
                return True
            if snapshot.score < self.config.min_alignment_score and not strong_enough:
                return True
            if (
                snapshot.funding_rate is not None
                and snapshot.funding_rate > self.config.max_abs_funding_rate
                and snapshot.long_account is not None
                and snapshot.long_account > self.config.max_crowded_long_account
            ):
                return True

        if intent.action == TradeAction.OPEN_SHORT:
            if (
                snapshot.symbol_momentum_score
                > self.config.block_short_symbol_momentum_above
            ):
                return True
            if snapshot.major_market_score > self.config.block_short_major_market_above:
                return True
            if snapshot.score > -self.config.min_alignment_score and not strong_enough:
                return True
            if (
                snapshot.funding_rate is not None
                and snapshot.funding_rate < -self.config.max_abs_funding_rate
                and snapshot.long_account is not None
                and snapshot.long_account < self.config.min_crowded_short_account
            ):
                return True

        return False

    def _get_tickers(self) -> list[dict]:
        now = time.time()
        if self._tickers and now - self._tickers_at < self.config.refresh_seconds:
            return self._tickers
        self._tickers = self.binance.list_24h_tickers()
        self._tickers_at = now
        return self._tickers

    def _market_breadth_score(self, tickers: list[dict]) -> float:
        total_volume = 0.0
        weighted_change = 0.0
        positive_volume = 0.0

        for row in tickers:
            symbol = str(row.get("symbol", "")).upper()
            if not symbol.endswith("USDT"):
                continue
            try:
                quote_volume = float(row.get("quoteVolume", 0.0))
                change_pct = float(row.get("priceChangePercent", 0.0))
            except (TypeError, ValueError):
                continue
            if quote_volume <= 0:
                continue
            total_volume += quote_volume
            weighted_change += quote_volume * change_pct
            if change_pct > 0:
                positive_volume += quote_volume

        if total_volume <= 0:
            return 0.0

        avg_change = weighted_change / total_volume
        positive_ratio = positive_volume / total_volume
        return _clamp((avg_change / 5.0) * 0.65 + ((positive_ratio - 0.5) * 2) * 0.35, -1.0, 1.0)

    def _major_market_score(self, ticker_by_symbol: dict[str, dict]) -> float:
        changes = []
        for symbol in ["BTCUSDT", "ETHUSDT"]:
            row = ticker_by_symbol.get(symbol)
            if not row:
                continue
            try:
                changes.append(float(row.get("priceChangePercent", 0.0)))
            except (TypeError, ValueError):
                continue
        if not changes:
            return 0.0
        return _clamp((sum(changes) / len(changes)) / 4.0, -1.0, 1.0)

    def _symbol_momentum_score(
        self,
        symbol: str,
        ticker_by_symbol: dict[str, dict],
    ) -> float:
        row = ticker_by_symbol.get(symbol.upper())
        if not row:
            return 0.0
        try:
            change_pct = float(row.get("priceChangePercent", 0.0))
        except (TypeError, ValueError):
            return 0.0
        return _clamp(change_pct / 10.0, -1.0, 1.0)


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))
