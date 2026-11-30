"""API tests with models stubbed out (deterministic, no downloads)."""
import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app import main as app_main
from app.main import app

client = TestClient(app)


def _tone_wav(seconds=1.0):
    sr = 16000
    t = np.arange(int(sr * seconds)) / sr
    buf = io.BytesIO()
    sf.write(buf, 0.5 * np.sin(2 * np.pi * 440 * t), sr, format="WAV")
    buf.seek(0)
    return buf


def test_health():
    assert client.get("/api/health").json()["status"] == "ok"


def test_analyze_with_stubbed_models(monkeypatch):
    monkeypatch.setattr(
        "app.main.transcribe.transcribe",
        lambda path: [
            {"start": 0.0, "end": 0.5, "text": "revenue grew this quarter"},
            {"start": 0.5, "end": 1.0, "text": "but margins remain under pressure"},
        ],
    )
    monkeypatch.setattr("app.main.sentiment.negativity", lambda text: 0.2)
    monkeypatch.setattr(
        "app.main.ret.post_call_returns",
        lambda ticker, date: {"return_1d_pct": 1.5, "return_5d_pct": -2.0,
                              "reason": None, "source": "stub"},
    )
    resp = client.post(
        "/api/analyze",
        files={"file": ("tone.wav", _tone_wav(), "audio/wav")},
        data={"ticker": "aapl", "call_date": "2026-01-05"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ticker"] == "AAPL"
    assert len(body["segments"]) == 2
    assert all("stress_score" in s for s in body["segments"])
    assert body["returns"]["return_5d_pct"] == -2.0
    assert body["sentiment_unavailable"] is False


def test_analyze_rejects_bad_ticker(monkeypatch):
    monkeypatch.setattr("app.main.transcribe.transcribe", lambda path: [])
    resp = client.post(
        "/api/analyze",
        files={"file": ("tone.wav", _tone_wav(), "audio/wav")},
        data={"ticker": "not a ticker!", "call_date": "2026-01-05"},
    )
    assert resp.status_code == 400


def test_backtest_reports_too_few_calls(monkeypatch):
    app_main.ANALYSES.clear()
    app_main.ANALYSES.append({
        "ticker": "AAPL", "call_date": "2026-01-05", "stress_score": 62.0,
        "returns": {"return_1d_pct": 1.0, "return_5d_pct": -1.0},
    })
    body = client.get("/api/backtest").json()
    assert body["n_calls"] == 1
    assert body["correlation_stress_vs_return_5d"] is None
    assert "too few calls" in body["note"]
