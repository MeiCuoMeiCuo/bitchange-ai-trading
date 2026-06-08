import unittest

from bitchange.cli import _live_risk_portfolio_snapshot
from bitchange.core.types import (
    OrderType,
    PortfolioState,
    RiskConfig,
    TradeAction,
    TradeIntent,
)
from bitchange.execution.live import LiveAccountSnapshot
from bitchange.risk.engine import RiskEngine


class LiveSizingTest(unittest.TestCase):
    def test_live_risk_portfolio_uses_exchange_wallet_not_config_equity(self) -> None:
        base = PortfolioState(starting_equity=1000.0, equity=1000.0)
        account = LiveAccountSnapshot(
            can_trade=True,
            can_deposit=True,
            can_withdraw=True,
            total_wallet_balance=170.0,
            available_balance=76.0,
            usdt_wallet_balance=171.0,
            usdt_available_balance=76.5,
            multi_assets_margin=True,
            open_positions=[
                {
                    "symbol": "HOMEUSDT",
                    "positionAmt": "12392",
                    "entryPrice": "0.0403795690769",
                    "markPrice": "0.041253",
                    "leverage": "5",
                    "positionSide": "LONG",
                }
            ],
        )

        live_portfolio = _live_risk_portfolio_snapshot(base, account, 123.0)

        self.assertAlmostEqual(live_portfolio.equity, 170.0)
        self.assertAlmostEqual(live_portfolio.starting_equity, 170.0)
        self.assertIn("HOMEUSDT", live_portfolio.positions)
        self.assertAlmostEqual(
            live_portfolio.total_margin_used(),
            12392 * 0.0403795690769 / 5,
            places=6,
        )

    def test_risk_margin_cap_uses_live_equity(self) -> None:
        portfolio = PortfolioState(starting_equity=170.0, equity=170.0)
        risk = RiskEngine(
            RiskConfig(
                max_leverage=5,
                max_risk_per_trade_fraction=0.026,
                use_kelly=False,
                max_margin_fraction_per_trade=0.34,
                max_total_margin_fraction=1.0,
                max_correlated_notional_fraction=10.0,
                min_confidence=0.0,
            )
        )
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="ENAUSDT",
            confidence=0.9,
            entry_type=OrderType.MARKET,
            leverage=5,
            risk_fraction=0.026,
            stop_loss_pct=0.01,
            take_profit_pct=0.10,
            max_hold_seconds=3600,
            reason="test",
        )

        decision = risk.evaluate(intent, portfolio, current_price=1.0, timestamp=123.0)

        self.assertTrue(decision.allowed)
        self.assertLessEqual(decision.estimated_margin, 170.0 * 0.34 * 1.001)


if __name__ == "__main__":
    unittest.main()
