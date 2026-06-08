import unittest
from types import SimpleNamespace
from typing import Optional

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    OrderType,
    PortfolioState,
    Position,
    PositionSide,
    TradeAction,
    TradeIntent,
)
from bitchange.cli import (
    PaperAccountRuntime,
    _multi_account_exposure_decision,
    build_strategy_variants,
)


class MultiAccountVariantsTest(unittest.TestCase):
    def test_builds_requested_number_of_named_variants(self) -> None:
        variants = build_strategy_variants(StrategyConfig(), accounts=10)

        self.assertEqual(len(variants), 10)
        self.assertEqual(len({name for name, _ in variants}), 10)

    def test_strict_variant_is_more_selective_than_base(self) -> None:
        base = StrategyConfig(
            min_edge=0.0025,
            min_signal_confidence=0.70,
            min_trend_quality=0.60,
            max_whipsaw_score=0.40,
        )

        variants = dict(build_strategy_variants(base, accounts=2))
        strict = variants["strict_trend"]

        self.assertGreaterEqual(strict.min_edge, base.min_edge)
        self.assertGreaterEqual(strict.min_signal_confidence, base.min_signal_confidence)
        self.assertGreaterEqual(strict.min_trend_quality, base.min_trend_quality)
        self.assertLessEqual(strict.max_whipsaw_score, base.max_whipsaw_score)

    def test_active_variant_names_prune_dead_weight_variants(self) -> None:
        variants = build_strategy_variants(
            StrategyConfig(
                active_variant_names=[
                    "confirmed_breakout",
                    "high_edge_only",
                ]
            ),
            accounts=4,
        )

        names = [name for name, _ in variants]
        self.assertEqual(
            names,
            [
                "high_edge_only",
                "confirmed_breakout",
                "high_edge_only_2",
                "confirmed_breakout_2",
            ],
        )

    def test_repeated_variants_become_stricter_satellites(self) -> None:
        base = StrategyConfig(
            active_variant_names=["strict_trend", "confirmed_breakout"],
            min_signal_confidence=0.68,
            min_trend_strength=0.68,
            min_trend_quality=0.60,
            max_whipsaw_score=0.42,
            min_opportunity_score=74.0,
            max_entries_per_run=4,
            max_correlated_symbol_side_accounts=4,
            tier_a_risk_multiplier=1.18,
        )

        variants = dict(build_strategy_variants(base, accounts=5))
        core = variants["strict_trend"]
        first_replay = variants["strict_trend_2"]
        satellite = variants["strict_trend_3"]

        self.assertEqual(first_replay.min_opportunity_score, core.min_opportunity_score)
        self.assertGreater(satellite.min_opportunity_score, core.min_opportunity_score)
        self.assertGreater(satellite.min_signal_confidence, core.min_signal_confidence)
        self.assertGreater(satellite.min_trend_quality, core.min_trend_quality)
        self.assertLess(satellite.max_whipsaw_score, core.max_whipsaw_score)
        self.assertLess(satellite.tier_a_risk_multiplier, core.tier_a_risk_multiplier)
        self.assertLessEqual(
            satellite.max_correlated_symbol_side_accounts,
            core.max_correlated_symbol_side_accounts,
        )

    def test_blocks_opposite_side_when_existing_group_is_not_losing(self) -> None:
        strategy = StrategyConfig(
            block_opposite_symbol_side_entries=True,
            opposite_symbol_side_min_score=76.0,
            opposite_symbol_side_min_loss_to_flip=4.0,
            opposite_symbol_side_max_accounts=3,
            max_correlated_symbol_side_accounts=4,
        )
        runtimes = [
            self._runtime(
                "acct-01",
                strategy,
                self._position(PositionSide.SHORT, entry_price=100.0),
            ),
            self._runtime("acct-02", strategy),
        ]

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=82.0),
            runtimes[1],
            runtimes,
            current_price=99.0,
        )

        self.assertIsNotNone(decision)
        self.assertFalse(decision.allowed)
        self.assertIn("opposite-side guard", decision.reason)

    def test_allows_high_score_flip_when_existing_group_is_losing(self) -> None:
        strategy = StrategyConfig(
            block_opposite_symbol_side_entries=True,
            opposite_symbol_side_min_score=76.0,
            opposite_symbol_side_min_loss_to_flip=4.0,
            opposite_symbol_side_max_accounts=3,
            max_correlated_symbol_side_accounts=4,
        )
        runtimes = [
            self._runtime(
                "acct-01",
                strategy,
                self._position(PositionSide.SHORT, entry_price=100.0),
            ),
            self._runtime("acct-02", strategy),
        ]

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=82.0),
            runtimes[1],
            runtimes,
            current_price=106.0,
        )

        self.assertIsNone(decision)

    def test_caps_opposite_side_flip_accounts(self) -> None:
        strategy = StrategyConfig(
            block_opposite_symbol_side_entries=True,
            opposite_symbol_side_min_score=76.0,
            opposite_symbol_side_min_loss_to_flip=4.0,
            opposite_symbol_side_max_accounts=1,
            max_correlated_symbol_side_accounts=4,
        )
        runtimes = [
            self._runtime(
                "acct-01",
                strategy,
                self._position(PositionSide.SHORT, entry_price=100.0),
            ),
            self._runtime(
                "acct-02",
                strategy,
                self._position(PositionSide.LONG, entry_price=105.0),
            ),
            self._runtime("acct-03", strategy),
        ]

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=82.0),
            runtimes[2],
            runtimes,
            current_price=106.0,
        )

        self.assertIsNotNone(decision)
        self.assertFalse(decision.allowed)

    def test_blocks_same_symbol_side_after_cross_account_edge_deteriorates(self) -> None:
        strategy = StrategyConfig(
            max_correlated_symbol_side_accounts=4,
            portfolio_symbol_side_quality_enabled=True,
            portfolio_symbol_side_quality_min_trades=2,
            portfolio_symbol_side_quality_lookback_trades=4,
            portfolio_symbol_side_quality_min_net_pnl=-8.0,
            portfolio_symbol_side_quality_min_win_rate=0.50,
            portfolio_symbol_side_quality_bypass_score=96.0,
        )
        runtimes = [
            self._runtime("acct-01", strategy),
            self._runtime("acct-02", strategy),
        ]
        runtimes[0].broker = SimpleNamespace(
            closed_trades=[
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": -5.0,
                    "fee": 0.1,
                    "closed_at": 100.0,
                }
            ]
        )
        runtimes[1].broker = SimpleNamespace(
            closed_trades=[
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": -4.0,
                    "fee": 0.1,
                    "closed_at": 120.0,
                }
            ]
        )

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=82.0),
            runtimes[1],
            runtimes,
            current_price=100.0,
        )

        self.assertIsNotNone(decision)
        self.assertFalse(decision.allowed)
        self.assertIn("symbol-side quality guard", decision.reason)

    def test_symbol_side_quality_guard_keeps_opposite_direction_available(self) -> None:
        strategy = StrategyConfig(
            max_correlated_symbol_side_accounts=4,
            portfolio_symbol_side_quality_enabled=True,
            portfolio_symbol_side_quality_min_trades=2,
            portfolio_symbol_side_quality_lookback_trades=4,
            portfolio_symbol_side_quality_min_net_pnl=-8.0,
            portfolio_symbol_side_quality_min_win_rate=0.50,
        )
        runtimes = [self._runtime("acct-01", strategy)]
        runtimes[0].broker = SimpleNamespace(
            closed_trades=[
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": -5.0,
                    "fee": 0.1,
                    "closed_at": 100.0,
                },
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": -4.0,
                    "fee": 0.1,
                    "closed_at": 120.0,
                },
            ]
        )

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_SHORT, score=82.0),
            runtimes[0],
            runtimes,
            current_price=100.0,
        )

        self.assertIsNone(decision)

    def test_symbol_side_quality_guard_allows_exceptional_signal(self) -> None:
        strategy = StrategyConfig(
            max_correlated_symbol_side_accounts=4,
            portfolio_symbol_side_quality_enabled=True,
            portfolio_symbol_side_quality_min_trades=2,
            portfolio_symbol_side_quality_lookback_trades=4,
            portfolio_symbol_side_quality_min_net_pnl=-8.0,
            portfolio_symbol_side_quality_min_win_rate=0.50,
            portfolio_symbol_side_quality_bypass_score=96.0,
        )
        runtimes = [self._runtime("acct-01", strategy)]
        runtimes[0].broker = SimpleNamespace(
            closed_trades=[
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": -5.0,
                    "fee": 0.1,
                    "closed_at": 100.0,
                },
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": -4.0,
                    "fee": 0.1,
                    "closed_at": 120.0,
                },
            ]
        )

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=97.0),
            runtimes[0],
            runtimes,
            current_price=100.0,
        )

        self.assertIsNone(decision)

    def test_symbol_profit_lock_blocks_after_large_cross_account_winner(self) -> None:
        strategy = StrategyConfig(
            max_correlated_symbol_side_accounts=4,
            portfolio_symbol_profit_lock_enabled=True,
            portfolio_symbol_profit_lock_net_pnl=50.0,
            portfolio_symbol_profit_lock_bypass_score=96.0,
        )
        runtimes = [
            self._runtime("acct-01", strategy),
            self._runtime("acct-02", strategy),
        ]
        runtimes[0].broker = SimpleNamespace(
            closed_trades=[
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": 56.0,
                    "fee": 0.2,
                    "closed_at": 100.0,
                }
            ],
            partial_closes=[],
        )

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=88.0),
            runtimes[1],
            runtimes,
            current_price=100.0,
        )

        self.assertIsNotNone(decision)
        self.assertFalse(decision.allowed)
        self.assertIn("symbol profit lock", decision.reason)

    def test_symbol_profit_lock_allows_exceptional_signal(self) -> None:
        strategy = StrategyConfig(
            max_correlated_symbol_side_accounts=4,
            portfolio_symbol_profit_lock_enabled=True,
            portfolio_symbol_profit_lock_net_pnl=50.0,
            portfolio_symbol_profit_lock_bypass_score=96.0,
        )
        runtimes = [self._runtime("acct-01", strategy)]
        runtimes[0].broker = SimpleNamespace(
            closed_trades=[
                {
                    "symbol": "FIDAUSDT",
                    "side": "LONG",
                    "pnl": 56.0,
                    "fee": 0.2,
                    "closed_at": 100.0,
                }
            ],
            partial_closes=[],
        )

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=97.0),
            runtimes[0],
            runtimes,
            current_price=100.0,
        )

        self.assertIsNone(decision)

    def test_symbol_profit_lock_counts_open_profit(self) -> None:
        strategy = StrategyConfig(
            max_correlated_symbol_side_accounts=4,
            portfolio_symbol_profit_lock_enabled=True,
            portfolio_symbol_profit_lock_net_pnl=50.0,
        )
        runtimes = [
            self._runtime(
                "acct-01",
                strategy,
                self._position(PositionSide.LONG, entry_price=100.0),
            ),
            self._runtime("acct-02", strategy),
        ]

        decision = _multi_account_exposure_decision(
            self._intent(TradeAction.OPEN_LONG, score=88.0),
            runtimes[1],
            runtimes,
            current_price=106.0,
        )

        self.assertIsNotNone(decision)
        self.assertFalse(decision.allowed)
        self.assertIn("mark-to-market", decision.reason)

    def _runtime(
        self,
        account_id: str,
        strategy: StrategyConfig,
        position: Optional[Position] = None,
    ) -> PaperAccountRuntime:
        portfolio = PortfolioState(starting_equity=1000.0, equity=1000.0)
        if position is not None:
            portfolio.positions[position.symbol] = position
        return PaperAccountRuntime(
            account_id=account_id,
            variant_name="test",
            strategy=strategy,
            portfolio=portfolio,
            coordinator=None,
            risk_engine=None,
            broker=None,
            trade_guard=None,
        )

    def _position(self, side: PositionSide, entry_price: float) -> Position:
        return Position(
            symbol="FIDAUSDT",
            side=side,
            quantity=10.0,
            initial_quantity=10.0,
            entry_price=entry_price,
            leverage=5,
            opened_at=100.0,
            stop_loss=110.0 if side == PositionSide.SHORT else 90.0,
            take_profit=80.0 if side == PositionSide.SHORT else 120.0,
            max_hold_seconds=3600,
            initial_risk_per_unit=10.0,
        )

    def _intent(self, action: TradeAction, score: float) -> TradeIntent:
        return TradeIntent(
            action=action,
            symbol="FIDAUSDT",
            confidence=0.80,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.01,
            stop_loss_pct=0.01,
            take_profit_pct=0.06,
            max_hold_seconds=3600,
            reason="test",
            opportunity_score=score,
            opportunity_tier="B",
        )


if __name__ == "__main__":
    unittest.main()
