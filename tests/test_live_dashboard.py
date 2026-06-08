from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bitchange.monitoring.live_dashboard import LiveDashboardState, read_jsonl_tail


class LiveDashboardTest(unittest.TestCase):
    def test_read_jsonl_tail_skips_invalid_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.jsonl"
            path.write_text(
                json.dumps({"symbol": "BTCUSDT"}) + "\n"
                "not-json\n"
                + json.dumps({"symbol": "ETHUSDT"}) + "\n",
                encoding="utf-8",
            )

            rows, errors = read_jsonl_tail(path, max_lines=10)

        self.assertEqual([row["symbol"] for row in rows], ["BTCUSDT", "ETHUSDT"])
        self.assertEqual(errors, 1)

    def test_snapshot_summarizes_live_decisions_without_account_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.jsonl"
            rows = [
                _decision("UBUSDT", "OPEN_SHORT", "HOLD", 73.3, False),
                _decision("USUSDT", "OPEN_LONG", "HOLD", 0.0, False),
                _decision("EPICUSDT", "OPEN_LONG", "OPEN_LONG", 88.0, True),
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            state = LiveDashboardState(
                log_path=path,
                include_account=False,
            )

            snapshot = state.snapshot()

        self.assertEqual(snapshot["summary"]["raw_actions"]["OPEN_LONG"], 2)
        self.assertEqual(snapshot["summary"]["raw_actions"]["OPEN_SHORT"], 1)
        self.assertEqual(snapshot["summary"]["risk"]["allowed"], 1)
        self.assertEqual(snapshot["summary"]["symbols"], 3)
        self.assertEqual(snapshot["symbols"][0]["symbol"], "EPICUSDT")
        self.assertFalse(snapshot["account"]["enabled"])


def _decision(
    symbol: str,
    raw_action: str,
    action: str,
    score: float,
    allowed: bool,
) -> dict:
    return {
        "step": 1,
        "timestamp": 1_780_494_473.0,
        "symbol": symbol,
        "price": 1.23,
        "features": {
            "return_10": 0.02 if "LONG" in raw_action else -0.02,
            "trend_strength": 0.8,
            "trend_quality": 0.7,
            "whipsaw_score": 0.2,
            "market_regime": "trend",
        },
        "prediction": {"confidence": 0.8, "expected_return": 0.01},
        "intent": {
            "action": action,
            "raw_action": raw_action,
            "confidence": 0.8,
            "opportunity_score": score,
            "reason": "test reason",
        },
        "risk": {
            "allowed": allowed,
            "reason": "ok" if allowed else "blocked reason",
        },
        "derivatives": {
            "open_interest_change_pct": -0.01,
            "funding_rate": 0.0001,
            "taker_buy_sell_ratio": 0.9,
        },
        "coin_type": {"coin_type": "liquidation_driven"},
        "live_execution": (
            {
                "placed": True,
                "dry_run": False,
                "blocked": False,
                "reason": "Live orders submitted.",
                "entry": {
                    "order": {
                        "quantity": 10,
                        "status": "NEW",
                    }
                },
            }
            if allowed
            else None
        ),
    }


if __name__ == "__main__":
    unittest.main()

