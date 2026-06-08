import unittest

from bitchange.research.backtest import _select_oos_walk_forward


def account(variant_name: str, net_pnl: float, orders: int = 10) -> dict:
    gross_profit = max(net_pnl, 0.0) + 5.0
    gross_loss = max(-net_pnl, 0.0) + 4.0
    return {
        "variant_name": variant_name,
        "net_pnl": net_pnl,
        "fees_paid": 1.0,
        "funding_paid": 0.0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "orders": orders,
        "long_orders": orders // 2,
        "short_orders": orders - orders // 2,
        "max_drawdown_pct": 0.01,
        "by_symbol_net_pnl": {"AAAUSDT": net_pnl},
        "entry_regime_counts": {"trend": 1},
    }


def fold(index: int, accounts: list[dict]) -> dict:
    return {"fold": index, "accounts": accounts}


class OosWalkForwardTest(unittest.TestCase):
    def test_insufficient_folds_is_not_selectable(self) -> None:
        folds = [fold(1, [account("a", 5.0)]), fold(2, [account("a", 5.0)])]
        result = _select_oos_walk_forward(folds, starting_equity=1000.0, gate_name="research")
        self.assertFalse(result["selectable"])
        self.assertIn("insufficient_folds", result["reason"])

    def test_selects_best_in_sample_variant(self) -> None:
        # IS folds (1-3): "winner" has the highest in-sample PnL.
        is_folds = [
            fold(i, [account("winner", 30.0), account("loser", 1.0)]) for i in range(1, 4)
        ]
        oos_folds = [
            fold(i, [account("winner", 8.0), account("loser", 2.0)]) for i in range(4, 7)
        ]
        result = _select_oos_walk_forward(
            is_folds + oos_folds, starting_equity=1000.0, gate_name="60"
        )
        self.assertTrue(result["selectable"])
        self.assertEqual(result["selected_variant"], "winner")
        self.assertEqual(result["is_windows"], 3)
        self.assertEqual(result["oos_windows"], 3)

    def test_in_sample_winner_failing_out_of_sample_does_not_pass(self) -> None:
        # Classic data snooping: best on IS, reverts to losing on OOS.
        is_folds = [fold(i, [account("lucky", 40.0), account("steady", 5.0)]) for i in range(1, 4)]
        oos_folds = [
            fold(4, [account("lucky", -6.0), account("steady", 5.0)]),
            fold(5, [account("lucky", -4.0), account("steady", 4.0)]),
            fold(6, [account("lucky", -5.0), account("steady", 6.0)]),
        ]
        result = _select_oos_walk_forward(
            is_folds + oos_folds, starting_equity=1000.0, gate_name="research"
        )
        self.assertTrue(result["selectable"])
        self.assertEqual(result["selected_variant"], "lucky")
        self.assertLess(result["oos_net_pnl"], 0.0)
        self.assertFalse(result["passed"])

    def test_consistent_edge_passes_loose_gate(self) -> None:
        is_folds = [fold(i, [account("edge", 12.0, orders=20)]) for i in range(1, 4)]
        oos_folds = [fold(i, [account("edge", 10.0, orders=20)]) for i in range(4, 7)]
        result = _select_oos_walk_forward(
            is_folds + oos_folds, starting_equity=1000.0, gate_name="60"
        )
        self.assertTrue(result["selectable"])
        self.assertTrue(result["passed"])
        self.assertGreater(result["oos_net_pnl"], 0.0)


if __name__ == "__main__":
    unittest.main()
