import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from bitchange.connectors.derivatives_history import (
    DerivativesReplay,
    _find_covering_binance_derivatives_cache,
    _snapshots_from_coinalyze_payload,
)
from bitchange.core.types import (
    DerivativesSnapshot,
    FeatureSnapshot,
    ModelPrediction,
    OrderType,
    TradeAction,
    TradeIntent,
)
from bitchange.models.meta import META_FEATURE_NAMES, build_meta_features


class DerivativesHistoryReplayTest(unittest.TestCase):
    def test_builds_coinalyze_snapshots_with_liquidation_features(self) -> None:
        payload = {
            "open_interest": [
                {
                    "symbol": "BILLUSDT_PERP.A",
                    "history": [
                        {"t": 1000, "c": 100.0},
                        {"t": 1300, "c": 112.0},
                    ],
                }
            ],
            "funding": [
                {
                    "symbol": "BILLUSDT_PERP.A",
                    "history": [{"t": 1300, "c": 0.0002}],
                }
            ],
            "long_short": [
                {
                    "symbol": "BILLUSDT_PERP.A",
                    "history": [{"t": 1300, "r": 1.4}],
                }
            ],
            "liquidation": [
                {
                    "symbol": "BILLUSDT_PERP.A",
                    "history": [{"t": 1300, "l": 20.0, "s": 80.0}],
                }
            ],
        }

        snapshots = _snapshots_from_coinalyze_payload("BILLUSDT", payload, 2)

        self.assertEqual(len(snapshots), 2)
        latest = snapshots[-1]
        self.assertAlmostEqual(latest.open_interest, 112.0)
        self.assertAlmostEqual(latest.open_interest_change_pct, 0.12)
        self.assertAlmostEqual(latest.funding_rate, 0.0002)
        self.assertAlmostEqual(latest.global_long_short_ratio, 1.4)
        self.assertAlmostEqual(latest.long_liquidation, 20.0)
        self.assertAlmostEqual(latest.short_liquidation, 80.0)
        self.assertAlmostEqual(latest.liquidation_imbalance, 0.6)

    def test_replay_returns_latest_non_stale_snapshot(self) -> None:
        replay = DerivativesReplay(
            {
                "BILLUSDT": [
                    DerivativesSnapshot("BILLUSDT", timestamp=1000.0, funding_rate=0.1),
                    DerivativesSnapshot("BILLUSDT", timestamp=1300.0, funding_rate=0.2),
                ]
            },
            max_staleness_seconds=600,
        )

        self.assertAlmostEqual(
            replay.snapshot("BILLUSDT", 1300.001).funding_rate,
            0.2,
        )
        self.assertIsNone(replay.snapshot("BILLUSDT", 2001.0))

    def test_finds_wider_binance_cache_for_reproducible_reruns(self) -> None:
        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            narrow = cache_dir / "binance_derivatives_BILLUSDT_5m_1200_2000.json"
            wider = cache_dir / "binance_derivatives_BILLUSDT_5m_1000_2200.json"
            narrow.write_text("{}", encoding="utf-8")
            wider.write_text("{}", encoding="utf-8")

            found = _find_covering_binance_derivatives_cache(
                cache_dir,
                "BILLUSDT",
                "5m",
                1200,
                2000,
            )

        self.assertEqual(found, wider)


class MetaModelDerivativesFeatureTest(unittest.TestCase):
    def test_meta_features_include_derivatives_context(self) -> None:
        intent = TradeIntent(
            action=TradeAction.OPEN_LONG,
            symbol="BILLUSDT",
            confidence=0.84,
            entry_type=OrderType.LIMIT,
            leverage=5,
            risk_fraction=0.004,
            stop_loss_pct=0.01,
            take_profit_pct=0.06,
            max_hold_seconds=3600,
            reason="test",
            opportunity_score=82.0,
        )
        prediction = ModelPrediction(
            symbol="BILLUSDT",
            timestamp=1.0,
            horizon_seconds=300,
            direction_prob={"up": 0.80, "down": 0.10, "flat": 0.10},
            expected_return=0.006,
            predicted_volatility=0.004,
            market_regime="trend",
            slippage_risk="low",
            confidence=0.84,
        )

        values = build_meta_features(
            FeatureSnapshot(
                symbol="BILLUSDT",
                timestamp=1.0,
                base_exchange="BINANCE",
                mid_price=0.07,
                return_1=0.002,
                return_3=0.007,
                return_10=0.018,
                trend_strength=0.86,
                trend_quality=0.66,
                whipsaw_score=0.28,
                range_position=0.78,
                ewma_volatility=0.004,
                order_book_imbalance=0.45,
                cross_exchange_spread=0.0002,
                max_spread_pct=0.0005,
                market_regime="trend",
            ),
            prediction,
            intent,
            DerivativesSnapshot(
                "BILLUSDT",
                timestamp=1.0,
                open_interest_change_pct=0.03,
                funding_rate=0.0002,
                global_long_short_ratio=1.5,
                top_trader_position_ratio=1.2,
                taker_buy_sell_ratio=1.1,
                long_liquidation=10.0,
                short_liquidation=40.0,
                liquidation_imbalance=0.6,
            ),
        )

        self.assertEqual(len(values), len(META_FEATURE_NAMES))
        self.assertGreater(values[META_FEATURE_NAMES.index("taker_flow_aligned")], 0)
        self.assertGreater(
            values[META_FEATURE_NAMES.index("liquidation_imbalance_aligned")],
            0,
        )


if __name__ == "__main__":
    unittest.main()
