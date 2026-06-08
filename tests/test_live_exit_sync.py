from bitchange.cli import _submit_live_reduce_close


class FakeLiveBroker:
    def __init__(self) -> None:
        self.calls = []

    def close_position_market(self, **kwargs):
        self.calls.append(kwargs)
        return {"placed": True, "request": kwargs}


def test_submit_live_reduce_close_sells_long_trade() -> None:
    broker = FakeLiveBroker()

    result = _submit_live_reduce_close(
        broker,
        {
            "symbol": "SOLUSDT",
            "side": "LONG",
            "quantity": 12.3,
        },
        reason="trend_stalled_timeout",
        timestamp=10.0,
    )

    assert result["placed"] is True
    assert broker.calls == [
        {
            "symbol": "SOLUSDT",
            "side": "SELL",
            "quantity": 12.3,
            "reason": "trend_stalled_timeout",
            "timestamp": 10.0,
        }
    ]


def test_submit_live_reduce_close_buys_short_trade() -> None:
    broker = FakeLiveBroker()

    _submit_live_reduce_close(
        broker,
        {
            "symbol": "HOMEUSDT",
            "side": "SHORT",
            "quantity": 1832.0,
        },
        reason="partial_take_profit_1",
        timestamp=11.0,
    )

    assert broker.calls[0]["side"] == "BUY"
