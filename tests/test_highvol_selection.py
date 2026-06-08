from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from bitchange.core.config import StrategyConfig, UniverseConfig
from bitchange.research.backtest import Candle
from scripts.backtest_highvol_1y import (
    _active_symbol_memory,
    _build_selection_routed_variants,
    _load_fold_selections,
    _rank_high_vol_symbols,
    _selection_quality_reject_reason,
    _selection_reject_reason,
    _selection_score,
    _selection_variant_route,
    _update_symbol_memory,
)


class HighVolSelectionTest(unittest.TestCase):
    def test_rejects_choppy_deep_drawdown_symbols(self) -> None:
        reason = _selection_reject_reason(
            return_pct=-15.0,
            max_drawdown_pct=61.0,
            trend_efficiency=0.03,
            range_pct=105.0,
        )

        self.assertTrue(reason)

    def test_accepts_clean_high_vol_trend(self) -> None:
        reason = _selection_reject_reason(
            return_pct=75.0,
            max_drawdown_pct=20.0,
            trend_efficiency=0.22,
            range_pct=110.0,
        )

        self.assertEqual(reason, "")

    def test_rejects_exhausted_pump_with_unstable_pullback(self) -> None:
        reason = _selection_reject_reason(
            return_pct=160.0,
            max_drawdown_pct=36.0,
            trend_efficiency=0.12,
            range_pct=240.0,
        )

        self.assertEqual(reason, "exhausted_pump_unstable")

    def test_selection_score_prefers_tradable_trend_over_raw_chop(self) -> None:
        clean_trend = _selection_score(
            realized_vol_pct=55.0,
            range_pct=120.0,
            return_pct=75.0,
            max_drawdown_pct=20.0,
            trend_efficiency=0.22,
            quote_volume=100_000_000.0,
        )
        raw_chop = _selection_score(
            realized_vol_pct=80.0,
            range_pct=160.0,
            return_pct=12.0,
            max_drawdown_pct=48.0,
            trend_efficiency=0.035,
            quote_volume=100_000_000.0,
        )

        self.assertGreater(clean_trend, raw_chop)

    def test_symbol_memory_can_exclude_or_penalize_active_losers(self) -> None:
        symbol_memory = {
            "BADUSDT": {"until_fold": 4, "penalty": 18.0},
            "OLDUSDT": {"until_fold": 1, "penalty": 40.0},
        }

        excluded, penalties = _active_symbol_memory(
            symbol_memory,
            current_fold=3,
            mode="exclude",
        )
        self.assertEqual(excluded, {"BADUSDT"})
        self.assertEqual(penalties, {})

        excluded, penalties = _active_symbol_memory(
            symbol_memory,
            current_fold=3,
            mode="penalize",
        )
        self.assertEqual(excluded, set())
        self.assertEqual(penalties, {"BADUSDT": 18.0})

    def test_symbol_memory_penalty_can_push_loser_below_clean_alternative(self) -> None:
        candles_by_symbol = {
            "BADUSDT": _trend_candles("BADUSDT", hourly_return=0.012),
            "GOODUSDT": _trend_candles("GOODUSDT", hourly_return=0.008),
        }

        unpenalized = _rank_high_vol_symbols(
            candles_by_symbol,
            start_ms=0,
            end_ms=24 * 60 * 60 * 1000,
            top_n=1,
            min_quote_volume=1_000_000.0,
            selection_days=1,
        )
        penalized = _rank_high_vol_symbols(
            candles_by_symbol,
            start_ms=0,
            end_ms=24 * 60 * 60 * 1000,
            top_n=2,
            min_quote_volume=1_000_000.0,
            selection_days=1,
            symbol_penalties={"BADUSDT": 100.0},
        )

        self.assertEqual(unpenalized[0]["symbol"], "BADUSDT")
        self.assertEqual(penalized[0]["symbol"], "GOODUSDT")
        self.assertGreater(penalized[1]["memory_penalty"], 0.0)

    def test_update_symbol_memory_scales_penalty_by_loss_severity(self) -> None:
        memory: dict[str, dict] = {}

        _update_symbol_memory(
            {
                "accounts": [
                    {
                        "by_symbol_net_pnl": {
                            "BADUSDT": -30.0,
                            "GOODUSDT": 25.0,
                        }
                    },
                    {"by_symbol_net_pnl": {"BADUSDT": -18.0}},
                ]
            },
            memory,
            current_fold=5,
            min_net=-24.0,
            cooldown_folds=3,
            base_penalty=10.0,
        )

        self.assertEqual(set(memory), {"BADUSDT"})
        self.assertEqual(memory["BADUSDT"]["until_fold"], 8)
        self.assertAlmostEqual(memory["BADUSDT"]["penalty"], 20.0)

    def test_load_fold_selections_replays_prior_summary_symbols(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(
                json.dumps(
                    {
                        "fold_selections": [
                            {
                                "fold": 2,
                                "symbols": ["billusdt", "TRUMPUSDT"],
                            },
                            {
                                "fold": 3,
                                "ranking": [
                                    {"symbol": "PEPEUSDT", "selection_score": 9.0}
                                ],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            selections = _load_fold_selections(str(path))

        self.assertEqual(selections[2]["symbols"], ["BILLUSDT", "TRUMPUSDT"])
        self.assertEqual(selections[3]["ranking"][0]["symbol"], "PEPEUSDT")

    def test_selection_variant_route_uses_complementary_rotation(self) -> None:
        config = _routed_config()

        route, names = _selection_variant_route(
            {
                "avg_selection_score": 18.0,
                "avg_return_pct": 12.0,
                "avg_trend_efficiency": 0.04,
                "top_trend_efficiency": 0.07,
                "positive_return_count": 5,
            },
            config,
        )

        self.assertEqual(route, "complementary")
        self.assertIn("pullback_filter", names)

    def test_selection_variant_route_keeps_core_for_low_return_noise(self) -> None:
        route, names = _selection_variant_route(
            {
                "avg_selection_score": 13.0,
                "avg_return_pct": 6.0,
                "avg_trend_efficiency": 0.02,
                "top_trend_efficiency": 0.046,
                "positive_return_count": 7,
            },
            _routed_config(),
        )

        self.assertEqual(route, "core")
        self.assertEqual(names, ["strict_trend", "confirmed_breakout"])

    def test_selection_variant_route_keeps_core_when_rotation_is_overheated(
        self,
    ) -> None:
        config = _routed_config()

        route, names = _selection_variant_route(
            {
                "avg_selection_score": 45.0,
                "avg_return_pct": 52.0,
                "avg_trend_efficiency": 0.12,
                "top_trend_efficiency": 0.22,
                "positive_return_count": 12,
            },
            config,
        )

        self.assertEqual(route, "core")
        self.assertEqual(names, ["strict_trend", "confirmed_breakout"])

    def test_selection_variant_route_uses_breakout_group_for_late_strong_trend(
        self,
    ) -> None:
        route, names = _selection_variant_route(
            {
                "avg_selection_score": 57.0,
                "avg_return_pct": 76.0,
                "avg_trend_efficiency": 0.09,
                "top_trend_efficiency": 0.131,
                "positive_return_count": 12,
            },
            _routed_config(),
        )

        self.assertEqual(route, "breakout_high")
        self.assertEqual(names, ["confirmed_breakout", "high_edge_only"])

    def test_selection_variant_route_uses_pullback_group_for_broad_rough_trend(
        self,
    ) -> None:
        route, names = _selection_variant_route(
            {
                "avg_selection_score": 43.4,
                "avg_return_pct": 62.7,
                "avg_trend_efficiency": 0.066,
                "top_trend_efficiency": 0.092,
                "positive_return_count": 12,
            },
            _routed_config(),
        )

        self.assertEqual(route, "pullback_high")
        self.assertEqual(names, ["pullback_filter", "high_edge_only"])

    def test_selection_variant_route_uses_high_edge_guard_for_false_breadth(
        self,
    ) -> None:
        route, names = _selection_variant_route(
            {
                "avg_selection_score": 55.0,
                "avg_return_pct": 82.0,
                "avg_trend_efficiency": 0.089,
                "top_trend_efficiency": 0.118,
                "positive_return_count": 12,
            },
            _routed_config(),
        )

        self.assertEqual(route, "high_edge_guard")
        self.assertEqual(names, ["high_edge_only"])

    def test_selection_quality_guard_skips_false_breadth_window(self) -> None:
        reason = _selection_quality_reject_reason(
            {
                "avg_selection_score": 55.0,
                "avg_return_pct": 82.0,
                "avg_trend_efficiency": 0.089,
                "top_trend_efficiency": 0.118,
                "positive_return_count": 12,
            },
            _routed_config(no_trade_guard=True),
        )

        self.assertEqual(reason, "selection_no_trade_false_breadth")

    def test_selection_quality_guard_skips_low_return_dispersion(self) -> None:
        reason = _selection_quality_reject_reason(
            {
                "avg_selection_score": 21.5,
                "avg_return_pct": 1.7,
                "avg_trend_efficiency": 0.059,
                "top_trend_efficiency": 0.164,
                "positive_return_count": 8,
            },
            _routed_config(no_trade_guard=True),
        )

        self.assertEqual(reason, "selection_no_trade_low_return_dispersion")

    def test_selection_quality_guard_skips_weak_breadth_decline(self) -> None:
        reason = _selection_quality_reject_reason(
            {
                "avg_selection_score": 39.0,
                "avg_return_pct": -18.0,
                "avg_trend_efficiency": 0.113,
                "top_trend_efficiency": 0.145,
                "positive_return_count": 2,
            },
            _routed_config(no_trade_guard=True),
        )

        self.assertEqual(reason, "selection_no_trade_weak_breadth_decline")

    def test_selection_quality_guard_skips_hard_decline_low_breadth(self) -> None:
        reason = _selection_quality_reject_reason(
            {
                "avg_selection_score": 18.0,
                "avg_return_pct": -37.0,
                "avg_trend_efficiency": 0.10,
                "top_trend_efficiency": 0.14,
                "positive_return_count": 1,
            },
            _routed_config(no_trade_guard=True),
        )

        self.assertEqual(reason, "selection_no_trade_hard_decline_low_breadth")

    def test_selection_quality_guard_skips_weak_breadth_noise(self) -> None:
        reason = _selection_quality_reject_reason(
            {
                "avg_selection_score": 22.5,
                "avg_return_pct": 17.4,
                "avg_trend_efficiency": 0.035,
                "top_trend_efficiency": 0.083,
                "positive_return_count": 11,
            },
            _routed_config(no_trade_guard=True),
        )

        self.assertEqual(reason, "selection_no_trade_weak_breadth_noise")

    def test_selection_quality_guard_skips_late_breakout_crowding(self) -> None:
        reason = _selection_quality_reject_reason(
            {
                "avg_selection_score": 57.0,
                "avg_return_pct": 76.0,
                "avg_trend_efficiency": 0.093,
                "top_trend_efficiency": 0.131,
                "positive_return_count": 12,
            },
            _routed_config(no_trade_guard=True),
        )

        self.assertEqual(reason, "selection_no_trade_late_breakout_crowding")

    def test_selection_variant_route_uses_high_edge_for_weak_breadth_noise(
        self,
    ) -> None:
        route, names = _selection_variant_route(
            {
                "avg_selection_score": 22.5,
                "avg_return_pct": 17.4,
                "avg_trend_efficiency": 0.035,
                "top_trend_efficiency": 0.083,
                "positive_return_count": 11,
            },
            _routed_config(),
        )

        self.assertEqual(route, "high_edge_guard")
        self.assertEqual(names, ["high_edge_only"])

    def test_selection_variant_route_uses_high_edge_guard_for_decline_few_leaders(
        self,
    ) -> None:
        route, names = _selection_variant_route(
            {
                "avg_selection_score": 39.0,
                "avg_return_pct": -18.0,
                "avg_trend_efficiency": 0.113,
                "top_trend_efficiency": 0.145,
                "positive_return_count": 2,
            },
            _routed_config(),
        )

        self.assertEqual(route, "high_edge_guard")
        self.assertEqual(names, ["high_edge_only"])

    def test_selection_routed_variants_builds_complementary_accounts(self) -> None:
        route, variants = _build_selection_routed_variants(
            _routed_config(),
            accounts=5,
            metrics={
                "avg_selection_score": 30.0,
                "avg_return_pct": 31.0,
                "avg_trend_efficiency": 0.07,
                "top_trend_efficiency": 0.11,
                "positive_return_count": 10,
            },
        )

        self.assertEqual(route, "complementary")
        self.assertEqual(
            [name for name, _ in variants],
            [
                "strict_trend",
                "pullback_filter",
                "high_edge_only",
                "confirmed_breakout",
                "runner_small_partials",
            ],
        )


def _trend_candles(symbol: str, hourly_return: float) -> list[Candle]:
    candles = []
    price = 100.0
    hour_ms = 60 * 60 * 1000
    for index in range(24):
        open_price = price
        close = open_price * (1.0 + hourly_return)
        candles.append(
            Candle(
                symbol=symbol,
                open_time_ms=index * hour_ms,
                close_time_ms=(index + 1) * hour_ms,
                open=open_price,
                high=max(open_price, close) * 1.01,
                low=min(open_price, close) * 0.99,
                close=close,
                volume=100_000.0,
                quote_volume=10_000_000.0,
            )
        )
        price = close
    return candles


def _routed_config(no_trade_guard: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        strategy=StrategyConfig(
            active_variant_names=["strict_trend", "confirmed_breakout"],
        ),
        universe=UniverseConfig(
            selection_no_trade_guard_enabled=no_trade_guard,
            selection_variant_routing_enabled=True,
            selection_variant_complementary_names=[
                "strict_trend",
                "confirmed_breakout",
                "pullback_filter",
                "high_edge_only",
                "runner_small_partials",
            ],
            selection_variant_breakout_names=[
                "confirmed_breakout",
                "high_edge_only",
            ],
            selection_variant_pullback_names=[
                "pullback_filter",
                "high_edge_only",
            ],
            selection_variant_high_edge_names=["high_edge_only"],
        ),
    )


if __name__ == "__main__":
    unittest.main()
