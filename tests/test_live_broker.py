from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bitchange.core.types import OrderType, RiskDecision, TradeAction, TradeIntent
from bitchange.execution.live import (
    LiveAccountSnapshot,
    LiveBroker,
    LiveTradingGuard,
    load_live_env,
)


class FakeBinanceClient:
    def __init__(self, dual_side_position: bool = False) -> None:
        self.created_orders = []
        self.created_algo_orders = []
        self.canceled_algo_orders = []
        self.leverage_changes = []
        self.dual_side_position = dual_side_position
        self.fail_algo_orders = False
        self.fail_algo_orders_remaining = 0

    def account(self):
        return {
            "canTrade": True,
            "canDeposit": True,
            "canWithdraw": True,
            "totalWalletBalance": "1000",
            "availableBalance": "1000",
            "multiAssetsMargin": False,
            "assets": [
                {
                    "asset": "USDT",
                    "walletBalance": "1000",
                    "availableBalance": "1000",
                }
            ],
        }

    def position_risk(self):
        return []

    def position_side_dual(self):
        return self.dual_side_position

    def exchange_info(self):
        return {
            "symbols": [
                {
                    "symbol": "SOLUSDT",
                    "filters": [
                        {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                        {
                            "filterType": "MARKET_LOT_SIZE",
                            "stepSize": "0.1",
                            "minQty": "0.1",
                        },
                        {"filterType": "MIN_NOTIONAL", "notional": "5"},
                    ],
                }
            ]
        }

    def change_leverage(self, symbol, leverage):
        self.leverage_changes.append((symbol, leverage))
        return {"symbol": symbol, "leverage": leverage}

    def create_order(self, params):
        self.created_orders.append(params)
        return {
            "orderId": len(self.created_orders),
            "clientOrderId": params.get("newClientOrderId"),
            "executedQty": params.get("quantity", "0"),
            "origQty": params.get("quantity", "0"),
            "status": "FILLED" if params.get("type") == "MARKET" else "NEW",
        }

    def create_algo_order(self, params):
        if self.fail_algo_orders_remaining > 0:
            self.fail_algo_orders_remaining -= 1
            raise RuntimeError("algo endpoint rejected protective order")
        if self.fail_algo_orders:
            raise RuntimeError("algo endpoint rejected protective order")
        self.created_algo_orders.append(params)
        return {
            "algoId": len(self.created_algo_orders),
            "clientAlgoId": params.get("clientAlgoId"),
            "algoStatus": "NEW",
        }

    def cancel_algo_order(self, symbol, client_algo_id="", algo_id=""):
        self.canceled_algo_orders.append(
            {
                "symbol": symbol,
                "clientAlgoId": client_algo_id,
                "algoId": algo_id,
            }
        )
        return {"symbol": symbol, "status": "CANCELED"}


class LiveBrokerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.kill_switch_path = Path(self._tmp.name) / "KILL_SWITCH"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_load_live_env_strips_matching_quotes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.live.local"
            path.write_text(
                'BINANCE_API_KEY="abc123"\n'
                "BINANCE_API_SECRET=secret456\n"
                'BITCHANGE_LIVE_TRADING_ENABLED="false"\n',
                encoding="utf-8",
            )

            env = load_live_env(path)

        self.assertEqual(env["BINANCE_API_KEY"], "abc123")
        self.assertEqual(env["BINANCE_API_SECRET"], "secret456")
        self.assertEqual(env["BITCHANGE_LIVE_TRADING_ENABLED"], "false")

    def test_guard_requires_two_live_confirmations(self) -> None:
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "false",
            }
        )

        decision = guard.evaluate()

        self.assertFalse(decision.allowed)
        self.assertIn("BITCHANGE_LIVE_CONFIRM_ACCOUNT", decision.reason)

    def test_guard_blocks_when_kill_switch_file_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kill = Path(tmp) / "KILL_SWITCH"
            kill.write_text("stop\n", encoding="utf-8")
            guard = LiveTradingGuard(
                {
                    "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                    "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
                },
                kill_switch_path=kill,
            )

            decision = guard.evaluate()

        self.assertFalse(decision.allowed)
        self.assertIn("Kill switch", decision.reason)

    def test_live_guard_uses_actual_account_baseline_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.live.local"
            path.write_text(
                'BITCHANGE_LIVE_TRADING_ENABLED="true"\n'
                'BITCHANGE_LIVE_CONFIRM_ACCOUNT="true"\n',
                encoding="utf-8",
            )
            guard = LiveTradingGuard.from_env(
                env_path=path,
                kill_switch_path=self.kill_switch_path,
                starting_equity=1000.0,
                max_daily_loss_fraction=0.12,
            )

            decision = guard.evaluate(_account(wallet=170.0))

        self.assertTrue(decision.allowed)
        self.assertEqual(guard.starting_equity, 0.0)

    def test_live_guard_env_starting_equity_override_still_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env.live.local"
            path.write_text(
                'BITCHANGE_LIVE_TRADING_ENABLED="true"\n'
                'BITCHANGE_LIVE_CONFIRM_ACCOUNT="true"\n'
                'BITCHANGE_LIVE_STARTING_EQUITY="1000"\n',
                encoding="utf-8",
            )
            guard = LiveTradingGuard.from_env(
                env_path=path,
                kill_switch_path=self.kill_switch_path,
                starting_equity=170.0,
                max_daily_loss_fraction=0.12,
            )

            decision = guard.evaluate(_account(wallet=170.0))

        self.assertFalse(decision.allowed)
        self.assertIn("baseline=1000.0000", decision.reason)

    def test_live_guard_session_baseline_blocks_after_real_drawdown(self) -> None:
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
            },
            kill_switch_path=self.kill_switch_path,
            max_daily_loss_fraction=0.12,
        )

        first = guard.evaluate(_account(wallet=170.0))
        second = guard.evaluate(_account(wallet=148.0))

        self.assertTrue(first.allowed)
        self.assertFalse(second.allowed)
        self.assertIn("baseline=170.0000", second.reason)

    def test_execute_is_dry_run_when_live_confirm_missing(self) -> None:
        client = FakeBinanceClient()
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "false",
            },
            kill_switch_path=self.kill_switch_path,
        )
        broker = LiveBroker(client, guard)

        report = broker.execute(_decision(), price=100.0, timestamp=10.0)

        self.assertIsNotNone(report)
        self.assertTrue(report.dry_run)
        self.assertTrue(report.blocked)
        self.assertEqual(client.created_orders, [])
        self.assertEqual(client.created_algo_orders, [])
        self.assertEqual(client.leverage_changes, [])
        self.assertEqual(report.entry.order.status, "DRY_RUN")
        self.assertEqual(report.entry.request.params()["quantity"], "12.3")
        self.assertEqual(len(report.protective_orders), 2)

    def test_execute_places_entry_and_protective_orders_when_guard_passes(self) -> None:
        client = FakeBinanceClient()
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
            },
            kill_switch_path=self.kill_switch_path,
        )
        broker = LiveBroker(client, guard)

        report = broker.execute(_decision(), price=100.0, timestamp=10.0)

        self.assertIsNotNone(report)
        self.assertTrue(report.placed)
        self.assertFalse(report.dry_run)
        self.assertEqual(client.leverage_changes, [("SOLUSDT", 5)])
        self.assertEqual(len(client.created_orders), 1)
        self.assertEqual(len(client.created_algo_orders), 2)
        entry = client.created_orders[0]
        stop, take_profit = client.created_algo_orders
        self.assertEqual(entry["type"], "MARKET")
        self.assertEqual(entry["side"], "BUY")
        self.assertNotIn("reduceOnly", entry)
        self.assertEqual(stop["type"], "STOP_MARKET")
        self.assertEqual(stop["algoType"], "CONDITIONAL")
        self.assertEqual(stop["side"], "SELL")
        self.assertEqual(stop["triggerPrice"], "98")
        self.assertEqual(stop["reduceOnly"], "true")
        self.assertEqual(take_profit["type"], "TAKE_PROFIT_MARKET")
        self.assertEqual(take_profit["triggerPrice"], "104")
        self.assertEqual(take_profit["algoType"], "CONDITIONAL")
        self.assertIn("clientAlgoId", stop)
        self.assertNotIn("newClientOrderId", stop)
        for order in client.created_orders:
            self.assertLessEqual(len(order["newClientOrderId"]), 36)
        for order in client.created_algo_orders:
            self.assertLessEqual(len(order["clientAlgoId"]), 36)

    def test_execute_uses_position_side_for_hedge_mode(self) -> None:
        client = FakeBinanceClient(dual_side_position=True)
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
            },
            kill_switch_path=self.kill_switch_path,
        )
        broker = LiveBroker(client, guard)

        report = broker.execute(
            _decision(action=TradeAction.OPEN_SHORT),
            price=100.0,
            timestamp=10.0,
        )

        self.assertIsNotNone(report)
        self.assertTrue(report.placed)
        entry = client.created_orders[0]
        stop, take_profit = client.created_algo_orders
        self.assertEqual(entry["side"], "SELL")
        self.assertEqual(entry["positionSide"], "SHORT")
        self.assertNotIn("reduceOnly", entry)
        self.assertEqual(stop["side"], "BUY")
        self.assertEqual(stop["positionSide"], "SHORT")
        self.assertEqual(stop["closePosition"], "true")
        self.assertNotIn("quantity", stop)
        self.assertNotIn("reduceOnly", stop)
        self.assertEqual(take_profit["positionSide"], "SHORT")
        self.assertEqual(take_profit["closePosition"], "true")
        self.assertNotIn("quantity", take_profit)

    def test_protective_order_failure_emergency_closes_and_engages_kill_switch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kill = Path(tmp) / "KILL_SWITCH"
            client = FakeBinanceClient()
            client.fail_algo_orders = True
            guard = LiveTradingGuard(
                {
                    "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                    "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
                },
                kill_switch_path=kill,
            )
            broker = LiveBroker(
                client,
                guard,
                protective_order_retry_attempts=0,
                protective_order_retry_delay_seconds=0,
            )

            report = broker.execute(_decision(), price=100.0, timestamp=10.0)

            self.assertIsNotNone(report)
            self.assertFalse(report.placed)
            self.assertTrue(report.blocked)
            self.assertIn("emergency close submitted", report.reason)
            self.assertIsNotNone(report.emergency_close)
            self.assertTrue(kill.exists())
            self.assertIn("emergency_close=submitted", kill.read_text(encoding="utf-8"))
            self.assertEqual(len(client.created_orders), 2)
            self.assertEqual(client.created_algo_orders, [])
            emergency = client.created_orders[1]
            self.assertEqual(emergency["type"], "MARKET")
            self.assertEqual(emergency["side"], "SELL")
            self.assertEqual(emergency["quantity"], "12.3")
            self.assertEqual(emergency["reduceOnly"], "true")

    def test_protective_order_retry_can_recover_without_kill_switch(self) -> None:
        client = FakeBinanceClient()
        client.fail_algo_orders_remaining = 1
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
            },
            kill_switch_path=self.kill_switch_path,
        )
        broker = LiveBroker(
            client,
            guard,
            protective_order_retry_attempts=1,
            protective_order_retry_delay_seconds=0,
        )

        report = broker.execute(_decision(), price=100.0, timestamp=10.0)

        self.assertIsNotNone(report)
        self.assertTrue(report.placed)
        self.assertFalse(report.blocked)
        self.assertFalse(self.kill_switch_path.exists())
        self.assertEqual(len(client.created_orders), 1)
        self.assertEqual(len(client.created_algo_orders), 2)
        self.assertIsNone(report.emergency_close)

    def test_hedge_mode_emergency_close_uses_position_side_without_reduce_only(self) -> None:
        client = FakeBinanceClient(dual_side_position=True)
        client.fail_algo_orders = True
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
            },
            kill_switch_path=self.kill_switch_path,
        )
        broker = LiveBroker(
            client,
            guard,
            protective_order_retry_attempts=0,
            protective_order_retry_delay_seconds=0,
        )

        report = broker.execute(
            _decision(action=TradeAction.OPEN_SHORT),
            price=100.0,
            timestamp=10.0,
        )

        self.assertIsNotNone(report)
        self.assertFalse(report.placed)
        self.assertTrue(report.blocked)
        self.assertIsNotNone(report.emergency_close)
        self.assertEqual(len(client.created_orders), 2)
        emergency = client.created_orders[1]
        self.assertEqual(emergency["type"], "MARKET")
        self.assertEqual(emergency["side"], "BUY")
        self.assertEqual(emergency["positionSide"], "SHORT")
        self.assertNotIn("reduceOnly", emergency)

    def test_reduce_only_close_can_run_when_kill_switch_blocks_new_entries(self) -> None:
        self.kill_switch_path.write_text("stop new entries\n", encoding="utf-8")
        client = FakeBinanceClient()
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
            },
            kill_switch_path=self.kill_switch_path,
        )
        broker = LiveBroker(client, guard)

        report = broker.close_position_market(
            symbol="SOLUSDT",
            side="SELL",
            quantity=12.345,
            reason="trend_stalled_timeout",
            timestamp=10.0,
        )

        self.assertTrue(report.placed)
        self.assertFalse(report.dry_run)
        self.assertTrue(report.guard is not None)
        self.assertFalse(report.guard.allowed)
        self.assertEqual(len(client.created_orders), 1)
        close_order = client.created_orders[0]
        self.assertEqual(close_order["type"], "MARKET")
        self.assertEqual(close_order["side"], "SELL")
        self.assertEqual(close_order["quantity"], "12.3")
        self.assertEqual(close_order["reduceOnly"], "true")

    def test_force_dry_run_never_places_orders_even_when_guard_passes(self) -> None:
        client = FakeBinanceClient()
        guard = LiveTradingGuard(
            {
                "BITCHANGE_LIVE_TRADING_ENABLED": "true",
                "BITCHANGE_LIVE_CONFIRM_ACCOUNT": "true",
            },
            kill_switch_path=self.kill_switch_path,
        )
        broker = LiveBroker(client, guard, force_dry_run=True)

        report = broker.execute(_decision(), price=100.0, timestamp=10.0)

        self.assertIsNotNone(report)
        self.assertTrue(report.dry_run)
        self.assertFalse(report.placed)
        self.assertEqual(report.reason, "Forced live shadow dry run; no Binance order submitted.")
        self.assertEqual(client.created_orders, [])
        self.assertEqual(client.created_algo_orders, [])
        self.assertEqual(client.leverage_changes, [])


def _decision(action: TradeAction = TradeAction.OPEN_LONG) -> RiskDecision:
    intent = TradeIntent(
        action=action,
        symbol="SOLUSDT",
        confidence=0.9,
        entry_type=OrderType.LIMIT,
        leverage=5,
        risk_fraction=0.01,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
        max_hold_seconds=3600,
        reason="test",
    )
    return RiskDecision(
        allowed=True,
        reason="ok",
        intent=intent,
        suggested_quantity=12.345,
        estimated_margin=246.9,
        estimated_loss=24.69,
    )


def _account(wallet: float) -> LiveAccountSnapshot:
    return LiveAccountSnapshot(
        can_trade=True,
        can_deposit=True,
        can_withdraw=True,
        total_wallet_balance=wallet,
        available_balance=wallet,
        usdt_wallet_balance=wallet,
        usdt_available_balance=wallet,
        multi_assets_margin=True,
        open_positions=[],
    )


if __name__ == "__main__":
    unittest.main()
