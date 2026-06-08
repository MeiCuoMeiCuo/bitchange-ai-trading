from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TradeAction(str, Enum):
    HOLD = "HOLD"
    OPEN_LONG = "OPEN_LONG"
    OPEN_SHORT = "OPEN_SHORT"
    CLOSE_POSITION = "CLOSE_POSITION"


class PositionSide(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


@dataclass(frozen=True)
class MarketSnapshot:
    exchange: str
    symbol: str
    timestamp: float
    bid: float
    ask: float
    last: float
    bid_size: float = 0.0
    ask_size: float = 0.0
    volume_24h: float = 0.0

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2
        return self.last

    @property
    def spread_pct(self) -> float:
        if self.mid <= 0:
            return 0.0
        return (self.ask - self.bid) / self.mid


@dataclass(frozen=True)
class FeatureSnapshot:
    symbol: str
    timestamp: float
    base_exchange: str
    mid_price: float
    return_1: float
    ewma_volatility: float
    order_book_imbalance: float
    cross_exchange_spread: float
    max_spread_pct: float
    market_regime: str
    return_3: float = 0.0
    return_10: float = 0.0
    trend_strength: float = 0.0
    trend_quality: float = 1.0
    whipsaw_score: float = 0.0
    range_position: float = 0.5
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelPrediction:
    symbol: str
    timestamp: float
    horizon_seconds: int
    direction_prob: dict[str, float]
    expected_return: float
    predicted_volatility: float
    market_regime: str
    slippage_risk: str
    confidence: float
    reasons: list[str] = field(default_factory=list)
    trend_return: float = 0.0
    trend_strength: float = 0.0
    model_name: str = "simple"


@dataclass(frozen=True)
class SentimentSnapshot:
    symbol: str
    timestamp: float
    score: float
    market_breadth_score: float
    major_market_score: float
    symbol_momentum_score: float
    crowding_score: float
    funding_rate: float | None = None
    long_short_ratio: float | None = None
    long_account: float | None = None
    short_account: float | None = None
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DerivativesSnapshot:
    symbol: str
    timestamp: float
    open_interest: float | None = None
    open_interest_change_pct: float | None = None
    funding_rate: float | None = None
    global_long_short_ratio: float | None = None
    top_trader_account_ratio: float | None = None
    top_trader_position_ratio: float | None = None
    taker_buy_sell_ratio: float | None = None
    taker_buy_volume: float | None = None
    taker_sell_volume: float | None = None
    long_liquidation: float | None = None
    short_liquidation: float | None = None
    liquidation_imbalance: float | None = None
    liquidation_stream: str | None = None
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TradeIntent:
    action: TradeAction
    symbol: str
    confidence: float
    entry_type: OrderType
    leverage: int
    risk_fraction: float
    stop_loss_pct: float
    take_profit_pct: float
    max_hold_seconds: int
    reason: str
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
    profit_protection_min_favorable_r: float = 0.0
    profit_protection_drawdown_r: float = 0.0
    profit_protection_min_current_r: float = 0.0
    opportunity_score: float = 0.0
    opportunity_tier: str = ""
    opportunity_score_bonus: float = 0.0
    max_correlated_accounts: int = 0
    created_by: str = "strategy_coordinator"
    prediction_model: str = "simple"


@dataclass(frozen=True)
class RiskConfig:
    max_leverage: int = 5
    max_risk_per_trade_fraction: float = 0.005
    use_kelly: bool = True
    kelly_fraction: float = 0.25
    max_kelly_risk_per_trade: float = 0.015
    max_correlated_notional_fraction: float = 0.5
    max_consecutive_losses: int = 4
    cooldown_after_losses_seconds: int = 14400
    max_margin_fraction_per_trade: float = 0.20
    min_margin_usdt_per_trade: float = 0.0
    min_margin_fraction_per_trade: float = 0.0
    min_margin_opportunity_score: float = 0.0
    max_total_margin_fraction: float = 0.50
    max_daily_loss_fraction: float = 0.02
    min_confidence: float = 0.55
    max_slippage_pct: float = 0.0015
    allow_short: bool = True
    allow_pyramiding: bool = False


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str
    intent: TradeIntent | None = None
    suggested_quantity: float = 0.0
    estimated_margin: float = 0.0
    estimated_loss: float = 0.0


@dataclass
class Position:
    symbol: str
    side: PositionSide
    quantity: float
    initial_quantity: float
    entry_price: float
    leverage: int
    opened_at: float
    stop_loss: float
    take_profit: float
    max_hold_seconds: int
    initial_risk_per_unit: float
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
    profit_protection_min_favorable_r: float = 0.0
    profit_protection_drawdown_r: float = 0.0
    profit_protection_min_current_r: float = 0.0
    first_take_profit_done: bool = False
    second_take_profit_done: bool = False
    best_price: float | None = None
    last_funding_at: float = 0.0

    def unrealized_pnl(self, price: float) -> float:
        if self.side == PositionSide.LONG:
            return (price - self.entry_price) * self.quantity
        return (self.entry_price - price) * self.quantity

    def margin_used(self) -> float:
        return self.quantity * self.entry_price / max(self.leverage, 1)

    def update_management(self, price: float) -> None:
        if self.initial_risk_per_unit <= 0:
            return

        if self.best_price is None:
            self.best_price = self.entry_price

        if self.side == PositionSide.LONG:
            self.best_price = max(self.best_price, price)
            favorable_r = (self.best_price - self.entry_price) / self.initial_risk_per_unit

            if self.breakeven_after_r > 0 and favorable_r >= self.breakeven_after_r:
                breakeven_stop = self.entry_price * (1 + self.breakeven_buffer_pct)
                self.stop_loss = max(self.stop_loss, breakeven_stop)

            if self.trailing_after_r > 0 and favorable_r >= self.trailing_after_r:
                trailing_stop = self.best_price - self.initial_risk_per_unit * self.trailing_distance_r
                self.stop_loss = max(self.stop_loss, trailing_stop)
        else:
            self.best_price = min(self.best_price, price)
            favorable_r = (self.entry_price - self.best_price) / self.initial_risk_per_unit

            if self.breakeven_after_r > 0 and favorable_r >= self.breakeven_after_r:
                breakeven_stop = self.entry_price * (1 - self.breakeven_buffer_pct)
                self.stop_loss = min(self.stop_loss, breakeven_stop)

            if self.trailing_after_r > 0 and favorable_r >= self.trailing_after_r:
                trailing_stop = self.best_price + self.initial_risk_per_unit * self.trailing_distance_r
                self.stop_loss = min(self.stop_loss, trailing_stop)

    def best_favorable_r(self) -> float:
        if self.initial_risk_per_unit <= 0:
            return 0.0

        best_price = self.best_price if self.best_price is not None else self.entry_price
        if self.side == PositionSide.LONG:
            return (best_price - self.entry_price) / self.initial_risk_per_unit
        return (self.entry_price - best_price) / self.initial_risk_per_unit

    def current_favorable_r(self, price: float) -> float:
        if self.initial_risk_per_unit <= 0:
            return 0.0
        if self.side == PositionSide.LONG:
            return (price - self.entry_price) / self.initial_risk_per_unit
        return (self.entry_price - price) / self.initial_risk_per_unit

    def should_close(self, price: float, timestamp: float) -> tuple[bool, str]:
        self.update_management(price)

        if self.side == PositionSide.LONG:
            if price <= self.stop_loss:
                return True, "stop_loss"
            if price >= self.take_profit:
                return True, "take_profit"
        else:
            if price >= self.stop_loss:
                return True, "stop_loss"
            if price <= self.take_profit:
                return True, "take_profit"

        if timestamp - self.opened_at >= self.max_hold_seconds:
            return True, "max_hold_time"

        if (
            self.exit_if_no_profit_after_seconds > 0
            and timestamp - self.opened_at >= self.exit_if_no_profit_after_seconds
        ):
            if self.side == PositionSide.LONG:
                threshold = self.entry_price * (1 + self.no_profit_buffer_pct)
                if price < threshold:
                    return True, "no_profit_timeout"
            else:
                threshold = self.entry_price * (1 - self.no_profit_buffer_pct)
                if price > threshold:
                    return True, "no_profit_timeout"

        if (
            self.progress_check_seconds > 0
            and self.min_progress_r > 0
            and timestamp - self.opened_at >= self.progress_check_seconds
            and self.best_favorable_r() < self.min_progress_r
        ):
            return True, "trend_stalled_timeout"

        if (
            self.profit_protection_min_favorable_r > 0
            and self.profit_protection_drawdown_r > 0
        ):
            best_r = self.best_favorable_r()
            current_r = self.current_favorable_r(price)
            if (
                best_r >= self.profit_protection_min_favorable_r
                and current_r >= self.profit_protection_min_current_r
                and best_r - current_r >= self.profit_protection_drawdown_r
            ):
                return True, "profit_protection_exit"

        return False, ""


@dataclass
class PortfolioState:
    starting_equity: float
    equity: float
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    corr_matrix: dict[str, dict[str, float]] = field(default_factory=dict)
    recent_trade_results: list[float] = field(default_factory=list)
    cooldown_until: float = 0.0

    def total_margin_used(self) -> float:
        return sum(position.margin_used() for position in self.positions.values())

    def unrealized_pnl(self, prices: dict[str, float]) -> float:
        total = 0.0
        for symbol, position in self.positions.items():
            price = prices.get(symbol)
            if price is not None:
                total += position.unrealized_pnl(price)
        return total


@dataclass(frozen=True)
class Order:
    order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    price: float
    timestamp: float
    status: str
    reason: str
