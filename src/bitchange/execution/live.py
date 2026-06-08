from __future__ import annotations

import hashlib
import hmac
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, InvalidOperation
from pathlib import Path
from typing import Any

from bitchange.core.types import Order, OrderSide, OrderType, RiskDecision, TradeAction


BINANCE_FUTURES_BASE_URL = "https://fapi.binance.com"
DEFAULT_ENV_PATH = ".env.live.local"
DEFAULT_KILL_SWITCH_PATH = "runs/live/KILL_SWITCH"


class LiveExecutionError(RuntimeError):
    pass


class ProtectiveOrderPlacementError(LiveExecutionError):
    def __init__(self, message: str, results: list["LiveOrderResult"]) -> None:
        super().__init__(message)
        self.results = results


@dataclass(frozen=True)
class LiveAccountSnapshot:
    can_trade: bool
    can_deposit: bool
    can_withdraw: bool
    total_wallet_balance: float
    available_balance: float
    usdt_wallet_balance: float
    usdt_available_balance: float
    multi_assets_margin: bool
    open_positions: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class BinanceSymbolRules:
    symbol: str
    tick_size: Decimal
    step_size: Decimal
    min_qty: Decimal
    min_notional: Decimal


@dataclass(frozen=True)
class BinanceOrderRequest:
    symbol: str
    side: str
    order_type: str
    quantity: Decimal | None
    price: Decimal | None = None
    stop_price: Decimal | None = None
    reduce_only: bool = False
    close_position: bool = False
    position_side: str = ""
    client_order_id: str = ""
    working_type: str = "MARK_PRICE"
    algo: bool = False

    def params(self) -> dict[str, str]:
        payload = {
            "symbol": self.symbol,
            "side": self.side,
            "type": self.order_type,
        }
        if self.algo:
            payload["algoType"] = "CONDITIONAL"
        if self.quantity is not None:
            payload["quantity"] = _decimal_to_exchange(self.quantity)
        if self.price is not None:
            payload["price"] = _decimal_to_exchange(self.price)
            payload["timeInForce"] = "GTC"
        if self.stop_price is not None:
            price_key = "triggerPrice" if self.algo else "stopPrice"
            payload[price_key] = _decimal_to_exchange(self.stop_price)
            payload["workingType"] = self.working_type
        if self.reduce_only:
            payload["reduceOnly"] = "true"
        if self.close_position:
            payload["closePosition"] = "true"
        if self.position_side:
            payload["positionSide"] = self.position_side
        if self.client_order_id:
            id_key = "clientAlgoId" if self.algo else "newClientOrderId"
            payload[id_key] = self.client_order_id
        return payload


@dataclass(frozen=True)
class LiveGuardDecision:
    allowed: bool
    reason: str


@dataclass(frozen=True)
class LiveOrderResult:
    request: BinanceOrderRequest
    order: Order
    response: dict[str, Any] | None = None


@dataclass(frozen=True)
class LiveExecutionReport:
    placed: bool
    dry_run: bool
    blocked: bool
    reason: str
    entry: LiveOrderResult | None = None
    protective_orders: list[LiveOrderResult] = field(default_factory=list)
    emergency_close: LiveOrderResult | None = None
    guard: LiveGuardDecision | None = None


class BinanceFuturesSignedClient:
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str = BINANCE_FUTURES_BASE_URL,
    ) -> None:
        if not api_key:
            raise LiveExecutionError("BINANCE_API_KEY is missing.")
        if not api_secret:
            raise LiveExecutionError("BINANCE_API_SECRET is missing.")
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url.rstrip("/")

    @classmethod
    def from_env(cls, env_path: str | Path = DEFAULT_ENV_PATH) -> "BinanceFuturesSignedClient":
        env = load_live_env(env_path)
        return cls(
            api_key=env.get("BINANCE_API_KEY", ""),
            api_secret=env.get("BINANCE_API_SECRET", ""),
        )

    def public_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        query = urllib.parse.urlencode(params or {})
        suffix = f"?{query}" if query else ""
        request = urllib.request.Request(
            f"{self.base_url}{path}{suffix}",
            headers={"User-Agent": "bitchange/0.1"},
        )
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))

    def signed_get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self._signed_request("GET", path, params or {})

    def signed_post(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self._signed_request("POST", path, params or {})

    def signed_delete(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return self._signed_request("DELETE", path, params or {})

    def account(self) -> dict[str, Any]:
        return self.signed_get("/fapi/v2/account")

    def position_side_dual(self) -> bool:
        payload = self.signed_get("/fapi/v1/positionSide/dual")
        value = payload.get("dualSidePosition") if isinstance(payload, dict) else False
        if isinstance(value, str):
            return value.lower() == "true"
        return bool(value)

    def position_risk(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params = {"symbol": symbol.upper()} if symbol else {}
        payload = self.signed_get("/fapi/v2/positionRisk", params)
        if isinstance(payload, dict):
            return [payload]
        return list(payload)

    def exchange_info(self) -> dict[str, Any]:
        return self.public_get("/fapi/v1/exchangeInfo")

    def change_leverage(self, symbol: str, leverage: int) -> dict[str, Any]:
        return self.signed_post(
            "/fapi/v1/leverage",
            {"symbol": symbol.upper(), "leverage": int(leverage)},
        )

    def change_margin_type(self, symbol: str, margin_type: str) -> dict[str, Any]:
        return self.signed_post(
            "/fapi/v1/marginType",
            {"symbol": symbol.upper(), "marginType": margin_type.upper()},
        )

    def create_order(self, params: dict[str, Any]) -> dict[str, Any]:
        return self.signed_post("/fapi/v1/order", params)

    def create_algo_order(self, params: dict[str, Any]) -> dict[str, Any]:
        return self.signed_post("/fapi/v1/algoOrder", params)

    def cancel_algo_order(
        self,
        symbol: str,
        client_algo_id: str = "",
        algo_id: str = "",
    ) -> dict[str, Any]:
        params = {"symbol": symbol.upper()}
        if client_algo_id:
            params["clientAlgoId"] = client_algo_id
        elif algo_id:
            params["algoId"] = algo_id
        return self.signed_delete("/fapi/v1/algoOrder", params)

    def open_algo_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        params = {"symbol": symbol.upper()} if symbol else {}
        payload = self.signed_get("/fapi/v1/openAlgoOrders", params)
        if isinstance(payload, dict):
            return [payload]
        return list(payload)

    def cancel_all_open_orders(self, symbol: str) -> dict[str, Any]:
        return self.signed_delete("/fapi/v1/allOpenOrders", {"symbol": symbol.upper()})

    def _signed_request(
        self,
        method: str,
        path: str,
        params: dict[str, Any],
    ) -> Any:
        payload = dict(params)
        payload["timestamp"] = int(time.time() * 1000)
        payload["recvWindow"] = int(payload.get("recvWindow", 5000))
        query = urllib.parse.urlencode(payload)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        url = f"{self.base_url}{path}?{query}&signature={signature}"
        request = urllib.request.Request(
            url,
            headers={
                "X-MBX-APIKEY": self.api_key,
                "User-Agent": "bitchange/0.1",
            },
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
            except Exception as parse_exc:  # pragma: no cover - defensive
                raise LiveExecutionError(f"Binance HTTP {exc.code}") from parse_exc
            code = body.get("code", exc.code)
            msg = body.get("msg", body)
            raise LiveExecutionError(f"Binance API error {code}: {msg}") from exc


class LiveTradingGuard:
    def __init__(
        self,
        env: dict[str, str],
        kill_switch_path: str | Path = DEFAULT_KILL_SWITCH_PATH,
        starting_equity: float = 0.0,
        max_daily_loss_fraction: float = 0.02,
    ) -> None:
        self.env = env
        self.kill_switch_path = Path(kill_switch_path)
        self.starting_equity = max(0.0, float(starting_equity or 0.0))
        self.max_daily_loss_fraction = max(0.0, float(max_daily_loss_fraction or 0.0))
        self._account_equity_baseline: float = 0.0

    @classmethod
    def from_env(
        cls,
        env_path: str | Path = DEFAULT_ENV_PATH,
        kill_switch_path: str | Path | None = None,
        starting_equity: float = 0.0,
        max_daily_loss_fraction: float = 0.02,
    ) -> "LiveTradingGuard":
        env = load_live_env(env_path)
        path = kill_switch_path or env.get(
            "BITCHANGE_KILL_SWITCH_FILE",
            DEFAULT_KILL_SWITCH_PATH,
        )
        env_starting_equity = _optional_float(env.get("BITCHANGE_LIVE_STARTING_EQUITY"))
        env_loss_fraction = _optional_float(env.get("BITCHANGE_MAX_DAILY_LOSS_FRACTION"))
        return cls(
            env=env,
            kill_switch_path=path,
            starting_equity=env_starting_equity if env_starting_equity is not None else 0.0,
            max_daily_loss_fraction=(
                env_loss_fraction if env_loss_fraction is not None else max_daily_loss_fraction
            ),
        )

    def evaluate(self, account: LiveAccountSnapshot | None = None) -> LiveGuardDecision:
        if _truthy(self.env.get("BITCHANGE_LIVE_TRADING_ENABLED")) is False:
            return LiveGuardDecision(
                False,
                "BITCHANGE_LIVE_TRADING_ENABLED is not true.",
            )
        if _truthy(self.env.get("BITCHANGE_LIVE_CONFIRM_ACCOUNT")) is False:
            return LiveGuardDecision(
                False,
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT is not true.",
            )
        if self.kill_switch_path.exists():
            return LiveGuardDecision(
                False,
                f"Kill switch file exists: {self.kill_switch_path}",
            )
        if account is not None and not account.can_trade:
            return LiveGuardDecision(False, "Binance Futures account cannot trade.")
        if (
            account is not None
            and self.max_daily_loss_fraction > 0
        ):
            baseline = self._live_equity_baseline(account)
            floor = baseline * (1.0 - self.max_daily_loss_fraction)
            if account.total_wallet_balance <= floor:
                return LiveGuardDecision(
                    False,
                    "Daily/account loss limit reached "
                    f"(wallet={account.total_wallet_balance:.4f}, "
                    f"baseline={baseline:.4f}, floor={floor:.4f}).",
                )
        return LiveGuardDecision(True, "Live trading guard passed.")

    def _live_equity_baseline(self, account: LiveAccountSnapshot) -> float:
        if self.starting_equity > 0:
            return self.starting_equity
        if self._account_equity_baseline <= 0:
            self._account_equity_baseline = max(0.0, account.total_wallet_balance)
        return self._account_equity_baseline

    def engage(self, reason: str = "") -> Path:
        self.kill_switch_path.parent.mkdir(parents=True, exist_ok=True)
        payload = reason.strip() or "manual kill switch engaged"
        self.kill_switch_path.write_text(payload + "\n", encoding="utf-8")
        return self.kill_switch_path

    def clear(self) -> None:
        try:
            self.kill_switch_path.unlink()
        except FileNotFoundError:
            return


class LiveBroker:
    def __init__(
        self,
        client: BinanceFuturesSignedClient,
        guard: LiveTradingGuard,
        dry_run_when_blocked: bool = True,
        force_dry_run: bool = False,
        protective_order_retry_attempts: int = 2,
        protective_order_retry_delay_seconds: float = 0.25,
    ) -> None:
        self.client = client
        self.guard = guard
        self.dry_run_when_blocked = dry_run_when_blocked
        self.force_dry_run = force_dry_run
        self.protective_order_retry_attempts = max(
            0,
            int(protective_order_retry_attempts),
        )
        self.protective_order_retry_delay_seconds = max(
            0.0,
            float(protective_order_retry_delay_seconds),
        )
        self._rules: dict[str, BinanceSymbolRules] | None = None
        self._dual_side_position: bool | None = None

    @classmethod
    def from_env(
        cls,
        env_path: str | Path = DEFAULT_ENV_PATH,
        kill_switch_path: str | Path | None = None,
        starting_equity: float = 0.0,
        max_daily_loss_fraction: float = 0.02,
        force_dry_run: bool = False,
    ) -> "LiveBroker":
        env = load_live_env(env_path)
        retry_attempts = int(
            _optional_float(env.get("BITCHANGE_PROTECTIVE_ORDER_RETRY_ATTEMPTS"))
            or 2
        )
        retry_delay = (
            _optional_float(env.get("BITCHANGE_PROTECTIVE_ORDER_RETRY_DELAY_SECONDS"))
            if env.get("BITCHANGE_PROTECTIVE_ORDER_RETRY_DELAY_SECONDS") is not None
            else None
        )
        client = BinanceFuturesSignedClient(
            api_key=env.get("BINANCE_API_KEY", ""),
            api_secret=env.get("BINANCE_API_SECRET", ""),
        )
        guard = LiveTradingGuard.from_env(
            env_path=env_path,
            kill_switch_path=kill_switch_path,
            starting_equity=starting_equity,
            max_daily_loss_fraction=max_daily_loss_fraction,
        )
        return cls(
            client=client,
            guard=guard,
            force_dry_run=force_dry_run,
            protective_order_retry_attempts=retry_attempts,
            protective_order_retry_delay_seconds=(
                retry_delay if retry_delay is not None else 0.25
            ),
        )

    def account_snapshot(self) -> LiveAccountSnapshot:
        account = self.client.account()
        positions = self.client.position_risk()
        open_positions = [
            row
            for row in positions
            if abs(_float(row.get("positionAmt"))) > 0.0
        ]
        assets = account.get("assets", [])
        usdt = next((row for row in assets if row.get("asset") == "USDT"), {})
        return LiveAccountSnapshot(
            can_trade=bool(account.get("canTrade")),
            can_deposit=bool(account.get("canDeposit")),
            can_withdraw=bool(account.get("canWithdraw")),
            total_wallet_balance=_float(account.get("totalWalletBalance")),
            available_balance=_float(account.get("availableBalance")),
            usdt_wallet_balance=_float(usdt.get("walletBalance")),
            usdt_available_balance=_float(usdt.get("availableBalance")),
            multi_assets_margin=bool(account.get("multiAssetsMargin")),
            open_positions=open_positions,
        )

    def execute(
        self,
        decision: RiskDecision,
        price: float,
        timestamp: float | None = None,
    ) -> LiveExecutionReport | None:
        if not decision.allowed or decision.intent is None:
            return None
        intent = decision.intent
        if intent.action not in {TradeAction.OPEN_LONG, TradeAction.OPEN_SHORT}:
            return None

        account = self.account_snapshot()
        guard_decision = self.guard.evaluate(account)
        dual_side_position = self._dual_side_position_enabled()
        entry_request, protective_requests = self._build_order_requests(
            decision,
            price,
            dual_side_position=dual_side_position,
        )
        if self.force_dry_run:
            return LiveExecutionReport(
                placed=False,
                dry_run=True,
                blocked=False,
                reason="Forced live shadow dry run; no Binance order submitted.",
                entry=self._request_to_result(entry_request, timestamp, "DRY_RUN"),
                protective_orders=[
                    self._request_to_result(request, timestamp, "DRY_RUN")
                    for request in protective_requests
                ],
                guard=guard_decision,
            )
        if not guard_decision.allowed:
            if not self.dry_run_when_blocked:
                return LiveExecutionReport(
                    placed=False,
                    dry_run=False,
                    blocked=True,
                    reason=guard_decision.reason,
                    guard=guard_decision,
                )
            return LiveExecutionReport(
                placed=False,
                dry_run=True,
                blocked=True,
                reason=f"Dry run only: {guard_decision.reason}",
                entry=self._request_to_result(entry_request, timestamp, "DRY_RUN"),
                protective_orders=[
                    self._request_to_result(request, timestamp, "DRY_RUN")
                    for request in protective_requests
                ],
                guard=guard_decision,
            )

        leverage_response = self.client.change_leverage(intent.symbol, intent.leverage)
        entry_response = self.client.create_order(entry_request.params())
        entry_result = self._request_to_result(
            entry_request,
            timestamp,
            status=str(entry_response.get("status", "SUBMITTED")),
            response={**entry_response, "leverage": leverage_response},
        )
        protective_results = []
        try:
            protective_results = self._submit_protective_orders(
                protective_requests,
                timestamp,
            )
        except ProtectiveOrderPlacementError as exc:
            protective_results = exc.results
            emergency_close = None
            emergency_error = ""
            try:
                emergency_close = self._emergency_close_unprotected_entry(
                    entry_request,
                    entry_response,
                    timestamp,
                )
                self._cancel_submitted_protective_orders(protective_results)
            except Exception as close_exc:  # noqa: BLE001 - must surface emergency failure
                emergency_error = str(close_exc)
            reason = (
                "Protective order placement failed after live entry; "
                "emergency close "
                + ("submitted" if emergency_close is not None else "failed")
                + "; kill switch engaged."
            )
            kill_reason = (
                "protective order placement failed after live entry: "
                f"{intent.symbol} {intent.action.value}: {exc}; "
                f"emergency_close={'submitted' if emergency_close is not None else 'failed'}"
            )
            if emergency_error:
                kill_reason += f": {emergency_error}"
            self.guard.engage(kill_reason)
            return LiveExecutionReport(
                placed=False,
                dry_run=False,
                blocked=True,
                reason=reason,
                entry=entry_result,
                protective_orders=protective_results,
                emergency_close=emergency_close,
                guard=guard_decision,
            )
        except Exception as exc:
            emergency_close = None
            emergency_error = ""
            try:
                emergency_close = self._emergency_close_unprotected_entry(
                    entry_request,
                    entry_response,
                    timestamp,
                )
                self._cancel_submitted_protective_orders(protective_results)
            except Exception as close_exc:  # noqa: BLE001 - must surface emergency failure
                emergency_error = str(close_exc)
            reason = (
                "Protective order placement failed after live entry; "
                "emergency close "
                + ("submitted" if emergency_close is not None else "failed")
                + "; kill switch engaged."
            )
            kill_reason = (
                "protective order placement failed after live entry: "
                f"{intent.symbol} {intent.action.value}: {exc}; "
                f"emergency_close={'submitted' if emergency_close is not None else 'failed'}"
            )
            if emergency_error:
                kill_reason += f": {emergency_error}"
            self.guard.engage(kill_reason)
            return LiveExecutionReport(
                placed=False,
                dry_run=False,
                blocked=True,
                reason=reason,
                entry=entry_result,
                protective_orders=protective_results,
                emergency_close=emergency_close,
                guard=guard_decision,
            )
        return LiveExecutionReport(
            placed=True,
            dry_run=False,
            blocked=False,
            reason="Live orders submitted.",
            entry=entry_result,
            protective_orders=protective_results,
            guard=guard_decision,
        )

    def close_position_market(
        self,
        symbol: str,
        side: str,
        quantity: float,
        reason: str = "manual_close",
        timestamp: float | None = None,
    ) -> LiveExecutionReport:
        account = self.account_snapshot()
        guard_decision = self.guard.evaluate(account)
        dual_side_position = self._dual_side_position_enabled()
        rules = self._symbol_rules(symbol)
        qty = self._round_quantity(symbol, quantity)
        position_side = ""
        reduce_only = True
        if dual_side_position:
            position_side = "LONG" if side.upper() == "SELL" else "SHORT"
            reduce_only = False
        request = BinanceOrderRequest(
            symbol=symbol.upper(),
            side=side.upper(),
            order_type="MARKET",
            quantity=qty,
            reduce_only=reduce_only,
            position_side=position_side,
            client_order_id=self._client_order_id(symbol, reason),
        )
        if not guard_decision.allowed:
            if not self._guard_allows_reduce_close(account, guard_decision):
                return LiveExecutionReport(
                    placed=False,
                    dry_run=True,
                    blocked=True,
                    reason=f"Dry run only: {guard_decision.reason}",
                    entry=self._request_to_result(request, timestamp, "DRY_RUN"),
                    guard=guard_decision,
                )
        if qty < rules.min_qty:
            return LiveExecutionReport(
                placed=False,
                dry_run=False,
                blocked=True,
                reason=f"Quantity {qty} is below minQty {rules.min_qty}.",
                guard=guard_decision,
            )
        response = self.client.create_order(request.params())
        return LiveExecutionReport(
            placed=True,
            dry_run=False,
            blocked=False,
            reason="Live reduce-only close submitted.",
            entry=self._request_to_result(
                request,
                timestamp,
                status=str(response.get("status", "SUBMITTED")),
                response=response,
            ),
            guard=guard_decision,
        )

    def _guard_allows_reduce_close(
        self,
        account: LiveAccountSnapshot,
        guard_decision: LiveGuardDecision,
    ) -> bool:
        if _truthy(self.guard.env.get("BITCHANGE_LIVE_TRADING_ENABLED")) is False:
            return False
        if _truthy(self.guard.env.get("BITCHANGE_LIVE_CONFIRM_ACCOUNT")) is False:
            return False
        if not account.can_trade:
            return False
        reason = guard_decision.reason.lower()
        return "kill switch" in reason or "loss limit" in reason

    def _build_order_requests(
        self,
        decision: RiskDecision,
        price: float,
        dual_side_position: bool = False,
    ) -> tuple[BinanceOrderRequest, list[BinanceOrderRequest]]:
        if decision.intent is None:
            raise LiveExecutionError("RiskDecision has no intent.")
        intent = decision.intent
        symbol = intent.symbol.upper()
        rules = self._symbol_rules(symbol)
        quantity = self._round_quantity(symbol, decision.suggested_quantity)
        notional = quantity * Decimal(str(price))
        if quantity < rules.min_qty:
            raise LiveExecutionError(
                f"{symbol} quantity {quantity} is below minQty {rules.min_qty}."
            )
        if rules.min_notional > 0 and notional < rules.min_notional:
            raise LiveExecutionError(
                f"{symbol} notional {notional} is below minNotional {rules.min_notional}."
            )

        is_long = intent.action == TradeAction.OPEN_LONG
        entry_side = "BUY" if is_long else "SELL"
        exit_side = "SELL" if is_long else "BUY"
        position_side = "LONG" if is_long else "SHORT"
        stop = price * (1.0 - intent.stop_loss_pct if is_long else 1.0 + intent.stop_loss_pct)
        take_profit = price * (
            1.0 + intent.take_profit_pct if is_long else 1.0 - intent.take_profit_pct
        )
        stop_round = "down" if is_long else "up"
        take_profit_round = "down" if is_long else "up"

        entry = BinanceOrderRequest(
            symbol=symbol,
            side=entry_side,
            order_type="MARKET",
            quantity=quantity,
            position_side=position_side if dual_side_position else "",
            client_order_id=self._client_order_id(symbol, "entry"),
        )
        protective = []
        if intent.stop_loss_pct > 0:
            protective.append(
                BinanceOrderRequest(
                    symbol=symbol,
                    side=exit_side,
                    order_type="STOP_MARKET",
                    quantity=None if dual_side_position else quantity,
                    stop_price=self._round_price(symbol, stop, stop_round),
                    reduce_only=not dual_side_position,
                    close_position=dual_side_position,
                    position_side=position_side if dual_side_position else "",
                    client_order_id=self._client_order_id(symbol, "stop"),
                    algo=True,
                )
            )
        if intent.take_profit_pct > 0:
            protective.append(
                BinanceOrderRequest(
                    symbol=symbol,
                    side=exit_side,
                    order_type="TAKE_PROFIT_MARKET",
                    quantity=None if dual_side_position else quantity,
                    stop_price=self._round_price(symbol, take_profit, take_profit_round),
                    reduce_only=not dual_side_position,
                    close_position=dual_side_position,
                    position_side=position_side if dual_side_position else "",
                    client_order_id=self._client_order_id(symbol, "tp"),
                    algo=True,
                )
            )
        return entry, protective

    def _submit_order_request(self, request: BinanceOrderRequest) -> dict[str, Any]:
        if request.algo:
            return self.client.create_algo_order(request.params())
        return self.client.create_order(request.params())

    def _submit_protective_orders(
        self,
        protective_requests: list[BinanceOrderRequest],
        timestamp: float | None,
    ) -> list[LiveOrderResult]:
        results: list[LiveOrderResult] = []
        for request in protective_requests:
            try:
                response = self._submit_order_request_with_retries(request)
            except Exception as exc:  # noqa: BLE001 - partial results must be retained
                raise ProtectiveOrderPlacementError(
                    f"Protective order placement failed: {exc}",
                    results,
                ) from exc
            results.append(
                self._request_to_result(
                    request,
                    timestamp,
                    status=str(
                        response.get("status")
                        or response.get("algoStatus")
                        or "SUBMITTED"
                    ),
                    response=response,
                )
            )
        return results

    def _submit_order_request_with_retries(
        self,
        request: BinanceOrderRequest,
    ) -> dict[str, Any]:
        attempts = self.protective_order_retry_attempts if request.algo else 0
        last_error: Exception | None = None
        for attempt in range(attempts + 1):
            try:
                return self._submit_order_request(request)
            except Exception as exc:  # noqa: BLE001 - exchange/network retries are best effort
                last_error = exc
                if attempt >= attempts:
                    break
                if self.protective_order_retry_delay_seconds > 0:
                    time.sleep(self.protective_order_retry_delay_seconds)
        if last_error is not None:
            raise last_error
        raise LiveExecutionError("Order request retry loop exited without a response.")

    def _emergency_close_unprotected_entry(
        self,
        entry_request: BinanceOrderRequest,
        entry_response: dict[str, Any],
        timestamp: float | None,
    ) -> LiveOrderResult:
        qty = self._entry_executed_quantity(entry_request, entry_response)
        if qty <= 0:
            raise LiveExecutionError("Cannot emergency close entry with zero executed quantity.")
        close_request = BinanceOrderRequest(
            symbol=entry_request.symbol,
            side="SELL" if entry_request.side == "BUY" else "BUY",
            order_type="MARKET",
            quantity=qty,
            reduce_only=not bool(entry_request.position_side),
            position_side=entry_request.position_side,
            client_order_id=self._client_order_id(entry_request.symbol, "emergency"),
        )
        response = self.client.create_order(close_request.params())
        return self._request_to_result(
            close_request,
            timestamp,
            status=str(response.get("status", "SUBMITTED")),
            response=response,
        )

    def _cancel_submitted_protective_orders(
        self,
        results: list[LiveOrderResult],
    ) -> None:
        for result in results:
            response = result.response or {}
            client_algo_id = str(
                response.get("clientAlgoId") or result.request.client_order_id or ""
            )
            algo_id = str(response.get("algoId") or "")
            if not client_algo_id and not algo_id:
                continue
            try:
                self.client.cancel_algo_order(
                    result.request.symbol,
                    client_algo_id=client_algo_id,
                    algo_id=algo_id,
                )
            except Exception:
                continue

    def _entry_executed_quantity(
        self,
        entry_request: BinanceOrderRequest,
        entry_response: dict[str, Any],
    ) -> Decimal:
        rules = self._symbol_rules(entry_request.symbol)
        for key in ("executedQty", "origQty"):
            value = entry_response.get(key)
            if value is None or str(value).strip() == "":
                continue
            try:
                parsed = Decimal(str(value))
            except InvalidOperation:
                continue
            if parsed > 0:
                return _quantize_to_step(parsed, rules.step_size, ROUND_DOWN)
        return entry_request.quantity or Decimal("0")

    def _dual_side_position_enabled(self) -> bool:
        if self._dual_side_position is None:
            self._dual_side_position = self.client.position_side_dual()
        return self._dual_side_position

    def _symbol_rules(self, symbol: str) -> BinanceSymbolRules:
        rules = self._load_rules()
        try:
            return rules[symbol.upper()]
        except KeyError as exc:
            raise LiveExecutionError(f"No exchange rules found for {symbol}.") from exc

    def _load_rules(self) -> dict[str, BinanceSymbolRules]:
        if self._rules is not None:
            return self._rules
        payload = self.client.exchange_info()
        parsed = {}
        for row in payload.get("symbols", []):
            symbol = str(row.get("symbol", "")).upper()
            if not symbol:
                continue
            filters = {item.get("filterType"): item for item in row.get("filters", [])}
            lot = filters.get("MARKET_LOT_SIZE") or filters.get("LOT_SIZE") or {}
            price = filters.get("PRICE_FILTER") or {}
            min_notional = filters.get("MIN_NOTIONAL") or {}
            parsed[symbol] = BinanceSymbolRules(
                symbol=symbol,
                tick_size=_decimal(price.get("tickSize"), "0.00000001"),
                step_size=_decimal(lot.get("stepSize"), "0.001"),
                min_qty=_decimal(lot.get("minQty"), "0"),
                min_notional=_decimal(
                    min_notional.get("notional") or min_notional.get("minNotional"),
                    "0",
                ),
            )
        self._rules = parsed
        return parsed

    def _round_quantity(self, symbol: str, quantity: float) -> Decimal:
        rules = self._symbol_rules(symbol)
        raw = Decimal(str(quantity))
        return _quantize_to_step(raw, rules.step_size, ROUND_DOWN)

    def _round_price(self, symbol: str, price: float, mode: str) -> Decimal:
        rules = self._symbol_rules(symbol)
        rounding = ROUND_CEILING if mode == "up" else ROUND_DOWN
        return _quantize_to_step(Decimal(str(price)), rules.tick_size, rounding)

    def _request_to_result(
        self,
        request: BinanceOrderRequest,
        timestamp: float | None,
        status: str,
        response: dict[str, Any] | None = None,
    ) -> LiveOrderResult:
        order = Order(
            order_id=request.client_order_id,
            symbol=request.symbol,
            side=OrderSide.BUY if request.side == "BUY" else OrderSide.SELL,
            order_type=(
                OrderType.MARKET
                if request.order_type in {"MARKET", "STOP_MARKET", "TAKE_PROFIT_MARKET"}
                else OrderType.LIMIT
            ),
            quantity=float(request.quantity or Decimal("0")),
            price=float(request.price or request.stop_price or Decimal("0")),
            timestamp=timestamp if timestamp is not None else time.time(),
            status=status,
            reason=request.client_order_id,
        )
        return LiveOrderResult(request=request, order=order, response=response)

    def _client_order_id(self, symbol: str, suffix: str) -> str:
        token = int(time.time() * 1000) % 1_000_000_000
        return f"bc-{symbol.lower()[:12]}-{suffix[:4]}-{token}"


def load_live_env(path: str | Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    env_path = Path(path)
    if not env_path.exists():
        return {}
    parsed = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if (
            len(value) >= 2
            and ((value[0] == value[-1] == '"') or (value[0] == value[-1] == "'"))
        ):
            value = value[1:-1]
        parsed[key] = value
    return parsed


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _optional_float(value: str | None) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _decimal(value: Any, default: str) -> Decimal:
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        parsed = Decimal(default)
    if parsed <= 0:
        return Decimal(default)
    return parsed


def _quantize_to_step(value: Decimal, step: Decimal, rounding) -> Decimal:
    if step <= 0:
        return value
    units = (value / step).to_integral_value(rounding=rounding)
    quantized = units * step
    exponent = step.normalize().as_tuple().exponent
    if exponent < 0:
        return quantized.quantize(Decimal(1).scaleb(exponent))
    return quantized


def _decimal_to_exchange(value: Decimal) -> str:
    if not value.is_finite() or value <= 0:
        return "0"
    return format(value.normalize(), "f")
