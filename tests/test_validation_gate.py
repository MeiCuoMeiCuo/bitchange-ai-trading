import unittest

from bitchange.research.backtest import _aggregate_validation, _validation_gate


def account(
    variant_name: str,
    net_pnl: float,
    by_symbol_net_pnl: dict[str, float],
) -> dict:
    return {
        "variant_name": variant_name,
        "net_pnl": net_pnl,
        "fees_paid": 1.0,
        "gross_profit": max(net_pnl, 1.0),
        "gross_loss": 0.5,
        "orders": 10,
        "long_orders": 6,
        "short_orders": 4,
        "max_drawdown_pct": 0.01,
        "by_symbol_net_pnl": by_symbol_net_pnl,
        "entry_regime_counts": {"trend": 2},
    }


class ValidationGateTest(unittest.TestCase):
    def test_90_gate_is_stricter_than_60_gate(self) -> None:
        self.assertGreater(
            _validation_gate("90")["min_orders"],
            _validation_gate("60")["min_orders"],
        )
        self.assertLess(
            _validation_gate("90")["max_symbol_profit_contribution"],
            _validation_gate("60")["max_symbol_profit_contribution"],
        )

    def test_90_gate_rejects_single_symbol_profit_concentration(self) -> None:
        folds = [
            {
                "accounts": [
                    account(
                        "concentrated",
                        10.0,
                        {"BILLUSDT": 9.0, "TRUMPUSDT": 1.0},
                    )
                ]
            }
            for _ in range(8)
        ]

        result = _aggregate_validation(
            folds,
            starting_equity=1000.0,
            gate_name="90",
        )[0]

        self.assertFalse(result["passed"])
        self.assertGreater(result["max_symbol_profit_contribution"], 0.35)


if __name__ == "__main__":
    unittest.main()
