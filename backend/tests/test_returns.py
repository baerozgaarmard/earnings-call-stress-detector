"""Return-window maths on fixed price fixtures (no network)."""
import datetime as dt

import pytest

from app.returns import _returns_from_closes, validate_ticker

CLOSES = [
    (dt.date(2026, 1, 5), 100.0),
    (dt.date(2026, 1, 6), 102.0),
    (dt.date(2026, 1, 7), 101.0),
    (dt.date(2026, 1, 8), 103.0),
    (dt.date(2026, 1, 9), 105.0),
    (dt.date(2026, 1, 12), 110.0),
]


def test_next_day_and_5day_returns():
    out = _returns_from_closes(CLOSES, dt.date(2026, 1, 5))
    assert out["return_1d_pct"] == pytest.approx(2.0)
    assert out["return_5d_pct"] == pytest.approx(10.0)
    assert out["base_close"] == 100.0


def test_weekend_call_date_uses_next_trading_day():
    out = _returns_from_closes(CLOSES, dt.date(2026, 1, 3))  # Saturday
    assert out["base_date"] == "2026-01-05"
    assert out["return_1d_pct"] == pytest.approx(2.0)


def test_call_date_after_last_close():
    out = _returns_from_closes(CLOSES, dt.date(2026, 1, 13))
    assert out["return_1d_pct"] is None and out["return_5d_pct"] is None
    assert out["reason"]


def test_ticker_validation():
    assert validate_ticker("aapl") == "AAPL"
    assert validate_ticker("BRK.B") == "BRK.B"
    with pytest.raises(ValueError):
        validate_ticker("aapl!")
    with pytest.raises(ValueError):
        validate_ticker("TOOLONGTICKER")
