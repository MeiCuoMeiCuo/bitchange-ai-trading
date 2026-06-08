import unittest
from dataclasses import replace

from bitchange.core.config import StrategyConfig
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.models.simple import SimplePredictionModel
from bitchange.strategy.coin_type import CoinTypeRouter, CoinTypeStrategyAdapter


class CoinTypeRouterTest(unittest.TestCase):
    def test_classifies_meme_symbol(self) -> None:
        router = CoinTypeRouter(StrategyConfig(coin_type_routing_enabled=True))

        snapshot = router.classify(self._features(symbol="1000PEPEUSDT"))

        self.assertEqual(snapshot.coin_type, "meme_high_vol")
        self.assertEqual(snapshot.model_family, "orderflow_momentum")

    def test_wide_spread_becomes_thin_liquidity(self) -> None:
        router = CoinTypeRouter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                coin_type_max_spread_for_thin_liquidity=0.0025,
            )
        )

        snapshot = router.classify(
            self._features(
                symbol="BTCUSDT",
                max_spread_pct=0.004,
            )
        )

        self.assertEqual(snapshot.coin_type, "thin_liquidity")
        self.assertIn("wide_spread", snapshot.notes)

    def test_choppy_symbol_blocks_trend_bucket(self) -> None:
        router = CoinTypeRouter(StrategyConfig(coin_type_routing_enabled=True))

        snapshot = router.classify(
            self._features(
                symbol="FIDAUSDT",
                trend_quality=0.30,
                whipsaw_score=0.82,
            )
        )

        self.assertEqual(snapshot.coin_type, "range_chop")
        self.assertEqual(snapshot.model_family, "chop_avoidance")

    def test_derivatives_shock_uses_liquidation_bucket(self) -> None:
        router = CoinTypeRouter(StrategyConfig(coin_type_routing_enabled=True))

        snapshot = router.classify(
            self._features(symbol="FIDAUSDT"),
            DerivativesSnapshot(
                symbol="FIDAUSDT",
                timestamp=1.0,
                liquidation_imbalance=0.62,
                taker_buy_sell_ratio=1.18,
            ),
        )

        self.assertEqual(snapshot.coin_type, "liquidation_driven")
        self.assertEqual(snapshot.strategy_family, "shock_follow_with_fast_deleveraging")

    def test_adapter_blocks_weak_chop_signal(self) -> None:
        config = StrategyConfig(
            coin_type_routing_enabled=True,
            opportunity_scoring_enabled=True,
            min_opportunity_score=78.0,
            coin_type_chop_score_add=10.0,
        )
        adapter = CoinTypeStrategyAdapter(config)

        adjusted, snapshot = adapter.apply(
            self._intent(TradeAction.OPEN_LONG, score=82.0),
            self._features(
                trend_quality=0.35,
                whipsaw_score=0.78,
            ),
            None,
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "range_chop")
        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIn("Coin-type gate blocked entry", adjusted.reason)

    def test_adapter_blocks_disabled_coin_type_even_when_score_is_strong(self) -> None:
        adapter = CoinTypeStrategyAdapter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                coin_type_disabled_types=["range_chop"],
                opportunity_scoring_enabled=True,
                min_opportunity_score=78.0,
                coin_type_chop_score_add=0.0,
            )
        )

        adjusted, snapshot = adapter.apply(
            self._intent(TradeAction.OPEN_LONG, score=99.0),
            self._features(
                trend_quality=0.32,
                whipsaw_score=0.82,
            ),
            None,
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "range_chop")
        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIn("coin type disabled", adjusted.reason)

    def test_adapter_blocks_unconfirmed_liquidation_shock(self) -> None:
        adapter = CoinTypeStrategyAdapter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                opportunity_scoring_enabled=True,
                min_opportunity_score=78.0,
                coin_type_liquidation_score_add=0.0,
                coin_type_liquidation_strong_score=96.0,
                coin_type_liquidation_min_aligned_return_3=0.005,
                coin_type_liquidation_min_trend_quality=0.66,
                coin_type_liquidation_max_whipsaw=0.34,
                coin_type_liquidation_min_taker_pressure=0.075,
                coin_type_liquidation_min_oi_change=0.006,
            )
        )

        adjusted, snapshot = adapter.apply(
            self._intent(TradeAction.OPEN_LONG, score=98.0),
            self._features(
                return_3=0.001,
                trend_quality=0.72,
                whipsaw_score=0.20,
            ),
            DerivativesSnapshot(
                symbol="FIDAUSDT",
                timestamp=1.0,
                liquidation_imbalance=0.50,
                open_interest_change_pct=0.008,
                taker_buy_sell_ratio=1.18,
            ),
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "liquidation_driven")
        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIn("lacks immediate price continuation", adjusted.reason)

    def test_adapter_requires_higher_score_for_large_alt_shorts(self) -> None:
        adapter = CoinTypeStrategyAdapter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                opportunity_scoring_enabled=True,
                min_opportunity_score=74.0,
                coin_type_large_alt_short_score_add=6.5,
            )
        )

        adjusted, snapshot = adapter.apply(
            self._intent(TradeAction.OPEN_SHORT, score=79.0),
            self._features(symbol="FIDAUSDT"),
            None,
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "large_alt")
        self.assertEqual(adjusted.action, TradeAction.HOLD)
        self.assertIn("required=82.0", adjusted.reason)

    def test_adapter_allows_confirmed_liquidation_continuation(self) -> None:
        adapter = CoinTypeStrategyAdapter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                opportunity_scoring_enabled=True,
                min_opportunity_score=78.0,
                coin_type_liquidation_score_add=0.0,
                coin_type_liquidation_risk_multiplier=0.36,
                coin_type_liquidation_strong_score=96.0,
                coin_type_liquidation_min_aligned_return_3=0.005,
                coin_type_liquidation_min_trend_quality=0.66,
                coin_type_liquidation_max_whipsaw=0.34,
                coin_type_liquidation_min_taker_pressure=0.075,
                coin_type_liquidation_min_oi_change=0.006,
            )
        )

        adjusted, snapshot = adapter.apply(
            self._intent(TradeAction.OPEN_LONG, score=98.0),
            self._features(
                return_3=0.008,
                trend_quality=0.74,
                whipsaw_score=0.18,
            ),
            DerivativesSnapshot(
                symbol="FIDAUSDT",
                timestamp=1.0,
                liquidation_imbalance=0.50,
                open_interest_change_pct=0.010,
                taker_buy_sell_ratio=1.22,
            ),
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "liquidation_driven")
        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)
        self.assertAlmostEqual(adjusted.risk_fraction, 0.02 * 0.36)
        self.assertIn("strategy=shock_follow_with_fast_deleveraging", adjusted.reason)

    def test_adapter_allows_high_vol_scalp_liquidation_override(self) -> None:
        adapter = CoinTypeStrategyAdapter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_coin_type_min_score=76.0,
                opportunity_scoring_enabled=True,
                min_opportunity_score=78.0,
                coin_type_liquidation_score_add=16.0,
                coin_type_liquidation_strong_score=96.0,
                coin_type_liquidation_min_aligned_return_3=0.005,
                coin_type_liquidation_min_taker_pressure=0.075,
                coin_type_liquidation_min_oi_change=0.006,
            )
        )

        adjusted, snapshot = adapter.apply(
            replace(
                self._intent(TradeAction.OPEN_LONG, score=80.0),
                created_by="high_vol_scalp",
            ),
            self._features(
                return_3=0.004,
                return_10=0.018,
                trend_strength=0.76,
                trend_quality=0.54,
                whipsaw_score=0.26,
            ),
            DerivativesSnapshot(
                symbol="FIDAUSDT",
                timestamp=1.0,
                liquidation_imbalance=0.52,
                open_interest_change_pct=-0.012,
                taker_buy_sell_ratio=0.82,
            ),
            None,
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "liquidation_driven")
        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)
        self.assertIn("strategy=shock_follow_with_fast_deleveraging", adjusted.reason)

    def test_adapter_allows_lower_score_high_vol_scalp_override(self) -> None:
        adapter = CoinTypeStrategyAdapter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_coin_type_min_score=70.0,
                opportunity_scoring_enabled=True,
                min_opportunity_score=78.0,
                coin_type_liquidation_score_add=16.0,
                coin_type_liquidation_strong_score=96.0,
            )
        )

        adjusted, snapshot = adapter.apply(
            replace(
                self._intent(TradeAction.OPEN_SHORT, score=72.0),
                created_by="high_vol_scalp",
            ),
            self._features(
                return_3=-0.004,
                return_10=-0.018,
                trend_strength=0.76,
                trend_quality=0.54,
                whipsaw_score=0.26,
            ),
            DerivativesSnapshot(
                symbol="FIDAUSDT",
                timestamp=1.0,
                liquidation_imbalance=-0.52,
                open_interest_change_pct=-0.012,
                taker_buy_sell_ratio=0.82,
            ),
            None,
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "liquidation_driven")
        self.assertEqual(adjusted.action, TradeAction.OPEN_SHORT)

    def test_high_vol_scalp_keeps_fast_partial_exits_after_coin_type_adapter(self) -> None:
        adapter = CoinTypeStrategyAdapter(
            StrategyConfig(
                coin_type_routing_enabled=True,
                high_vol_scalp_enabled=True,
                high_vol_scalp_coin_type_min_score=70.0,
                opportunity_scoring_enabled=True,
                min_opportunity_score=78.0,
                coin_type_liquidation_score_add=16.0,
            )
        )

        adjusted, snapshot = adapter.apply(
            replace(
                self._intent(TradeAction.OPEN_SHORT, score=80.0),
                created_by="high_vol_scalp",
                first_take_profit_r=1.4,
                first_take_profit_fraction=0.35,
                second_take_profit_r=2.4,
                second_take_profit_fraction=0.25,
                trailing_after_r=1.1,
            ),
            self._features(
                return_3=-0.006,
                return_10=-0.022,
                trend_strength=0.80,
                trend_quality=0.64,
                whipsaw_score=0.24,
            ),
            DerivativesSnapshot(
                symbol="FIDAUSDT",
                timestamp=1.0,
                liquidation_imbalance=-0.52,
                open_interest_change_pct=0.022,
                taker_buy_sell_ratio=0.82,
            ),
            None,
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "liquidation_driven")
        self.assertEqual(adjusted.action, TradeAction.OPEN_SHORT)
        self.assertAlmostEqual(adjusted.first_take_profit_r, 1.4)
        self.assertAlmostEqual(adjusted.second_take_profit_r, 2.4)
        self.assertAlmostEqual(adjusted.trailing_after_r, 1.1)

    def test_adapter_rescales_meme_risk_and_runner_exits(self) -> None:
        config = StrategyConfig(
            coin_type_routing_enabled=True,
            opportunity_scoring_enabled=True,
            min_opportunity_score=78.0,
            coin_type_meme_risk_multiplier=0.60,
        )
        adapter = CoinTypeStrategyAdapter(config)

        adjusted, snapshot = adapter.apply(
            self._intent(TradeAction.OPEN_LONG, score=95.0),
            self._features(symbol="TRUMPUSDT", trend_quality=0.70, whipsaw_score=0.20),
            None,
        )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.coin_type, "meme_high_vol")
        self.assertEqual(adjusted.action, TradeAction.OPEN_LONG)
        self.assertLess(adjusted.risk_fraction, 0.02)
        self.assertGreater(adjusted.take_profit_pct, 0.08)
        self.assertGreaterEqual(adjusted.first_take_profit_r, 2.0)
        self.assertGreaterEqual(adjusted.trailing_after_r, 3.0)

    def test_prediction_model_changes_by_coin_type(self) -> None:
        model = SimplePredictionModel()
        features = self._features(
            symbol="PEPEUSDT",
            return_1=0.004,
            return_3=0.009,
            return_10=0.010,
            order_book_imbalance=0.35,
            trend_strength=0.68,
            trend_quality=0.72,
            whipsaw_score=0.12,
        )

        meme_prediction = model.predict(features, "meme_high_vol")
        major_prediction = model.predict(features, "major")

        self.assertGreater(
            meme_prediction.direction_prob["up"],
            major_prediction.direction_prob["up"],
        )
        self.assertIn("coin_type_model=meme_high_vol", meme_prediction.reasons)

    def _intent(self, action: TradeAction, score: float) -> TradeIntent:
        return TradeIntent(
            action=action,
            symbol="FIDAUSDT",
            confidence=0.82,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.02,
            stop_loss_pct=0.012,
            take_profit_pct=0.080,
            max_hold_seconds=7200,
            reason="test",
            opportunity_score=score,
            opportunity_tier="A",
        )

    def _features(
        self,
        symbol: str = "FIDAUSDT",
        return_1: float = 0.001,
        return_3: float = 0.004,
        return_10: float = 0.012,
        range_position: float = 0.58,
        trend_strength: float = 0.70,
        trend_quality: float = 0.68,
        whipsaw_score: float = 0.20,
        order_book_imbalance: float = 0.12,
        cross_exchange_spread: float = 0.0,
        max_spread_pct: float = 0.0005,
    ) -> FeatureSnapshot:
        return FeatureSnapshot(
            symbol=symbol,
            timestamp=1.0,
            base_exchange="BINANCE",
            mid_price=1.0,
            return_1=return_1,
            return_3=return_3,
            return_10=return_10,
            ewma_volatility=0.004,
            order_book_imbalance=order_book_imbalance,
            cross_exchange_spread=cross_exchange_spread,
            max_spread_pct=max_spread_pct,
            market_regime="trend",
            trend_strength=trend_strength,
            trend_quality=trend_quality,
            whipsaw_score=whipsaw_score,
            range_position=range_position,
        )


if __name__ == "__main__":
    unittest.main()
