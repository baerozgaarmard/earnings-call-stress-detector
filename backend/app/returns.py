"""Post-call stock returns from real market data.

Primary source: yfinance (Yahoo Finance). Fallback: Stooq daily CSV
(https://stooq.com/q/d/l/?s=<ticker>.us&i=d), free, no key.
Both return adjusted closes; the function returns the close on/after the
call date and the closes 1 and 5 trading days later, as percent changes.

A call date with no trading data (weekend/holiday/unknown ticker) yields
None returns with a reason — never a fabricated price.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import re

import httpx

TICKER_RE = re.compile(r"^[A-Z0-9.\-]{1,10}$")


def validate_ticker(ticker: str) -> str:
    t = ticker.strip().upper()
    if not TICKER_RE.match(t):
        raise ValueError(f"invalid ticker: {ticker!r}")
    return t


def _returns_from_closes(closes: list[tuple[dt.date, float]], call_date: dt.date) -> dict:
    """closes: sorted (date, close). Finds first close on/after call_date."""
    base_idx = next((i for i, (d, _) in enumerate(closes) if d >= call_date), None)
    if base_idx is None:
        return {"return_1d_pct": None, "return_5d_pct": None,
                "reason": "no trading data on or after call date"}
    base = closes[base_idx][1]
    out = {"return_1d_pct": None, "return_5d_pct": None, "reason": None,
           "base_close": round(base, 2), "base_date": closes[base_idx][0].isoformat()}
    for key, offset in (("return_1d_pct", 1), ("return_5d_pct", 5)):
        idx = base_idx + offset
        if idx < len(closes):
            out[key] = round((closes[idx][1] / base - 1.0) * 100.0, 2)
    if out["return_1d_pct"] is None and out["return_5d_pct"] is None:
        out["reason"] = "call date is the latest trading day in the data"
    return out


def _via_yfinance(ticker: str, call_date: dt.date) -> dict:
    import yfinance as yf
    hist = yf.Ticker(ticker).history(
        start=call_date.isoformat(),
        end=(call_date + dt.timedelta(days=14)).isoformat(),
        auto_adjust=True,
    )
    if hist is None or hist.empty:
        raise ValueError("yfinance returned no rows")
    closes = [(d.date(), float(c)) for d, c in zip(hist.index, hist["Close"])]
    return _returns_from_closes(sorted(closes), call_date)


def _via_stooq(ticker: str, call_date: dt.date) -> dict:
    url = f"https://stooq.com/q/d/l/?s={ticker.lower()}.us&i=d"
    resp = httpx.get(url, timeout=30, follow_redirects=True)
    resp.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(resp.text)))
    closes = []
    for r in rows:
        try:
            closes.append((dt.date.fromisoformat(r["Date"]), float(r["Close"])))
        except (KeyError, ValueError):
            continue
    closes = [(d, c) for d, c in sorted(closes) if d >= call_date - dt.timedelta(days=1)]
    if not closes:
        raise ValueError("stooq returned no rows")
    return _returns_from_closes(closes, call_date)


def post_call_returns(ticker: str, call_date: dt.date) -> dict:
    """Returns dict with return_1d_pct / return_5d_pct (or None + reason),
    base_close/base_date, and source ('yfinance' or 'stooq')."""
    t = validate_ticker(ticker)
    errors = []
    for source, fn in (("yfinance", _via_yfinance), ("stooq", _via_stooq)):
        try:
            out = fn(t, call_date)
            out["source"] = source
            return out
        except Exception as e:  # noqa: BLE001 - fallback chain, error recorded
            errors.append(f"{source}: {e}")
    return {"return_1d_pct": None, "return_5d_pct": None,
            "reason": "price lookup failed: " + "; ".join(errors), "source": None}
