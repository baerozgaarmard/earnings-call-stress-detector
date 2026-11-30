"""FastAPI backend for the Earnings Call Stress Detector.

POST /api/analyze  (multipart: file, ticker, call_date)
  audio -> Whisper segments -> librosa prosody + FinBERT sentiment
  -> per-segment stress scores -> yfinance/Stooq post-call returns.
  The analysis is kept in an in-memory list (restart clears it).

GET /api/backtest
  stress score vs 5-day return across analysed calls, with Pearson r
  and an honest note when n is too small to conclude anything.

Degradation is explicit: if Whisper is unavailable the request fails
with 503 (no fabricated transcript); if FinBERT is unavailable the
response flags sentiment_unavailable and scores use prosody only.
"""
from __future__ import annotations

import datetime as dt
import os
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app import prosody, returns as ret, scoring, sentiment, transcribe

app = FastAPI(title="Earnings Call Stress Detector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
MAX_BYTES = 100 * 1024 * 1024
SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "sample", "sample_call.wav")

# In-memory store of analysed calls (restart clears it).
ANALYSES: list[dict] = []


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "whisper_model": transcribe.MODEL,
            "finbert_model": sentiment.MODEL_ID}


@app.get("/api/sample")
def sample() -> FileResponse:
    """Serves the bundled sample clip: 37.5 s of Piper TTS
    (en_US-lessac-medium) reading an earnings-style script. Synthetic —
    NOT a real CEO. Use ticker AAPL / 2025-01-30 to exercise the full
    pipeline including real post-call returns."""
    path = os.path.normpath(SAMPLE_PATH)
    if not os.path.exists(path):
        raise HTTPException(404, "sample clip not found")
    return FileResponse(path, media_type="audio/wav",
                        filename="sample_call.wav")


@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    ticker: str = Form(...),
    call_date: str = Form(...),
) -> dict:
    try:
        tick = ret.validate_ticker(ticker)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    try:
        cdate = dt.date.fromisoformat(call_date)
    except ValueError as e:
        raise HTTPException(400, f"call_date must be YYYY-MM-DD: {call_date}") from e
    if cdate > dt.date.today():
        raise HTTPException(400, "call_date cannot be in the future")

    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(400, f"unsupported audio type {ext!r}; use wav/mp3/m4a/flac/ogg")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(400, "audio file too large (max 100 MB)")
    if len(data) == 0:
        raise HTTPException(400, "empty audio file")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        try:
            segments = transcribe.transcribe(tmp_path)
        except transcribe.ModelUnavailable as e:
            raise HTTPException(503, str(e)) from e
        if not segments:
            raise HTTPException(422, "no speech detected in the audio")
        y = prosody.load_audio(tmp_path)

        enriched = []
        sentiment_unavailable = False
        for seg in segments:
            y_seg = prosody.segment_audio(y, seg["start"], seg["end"])
            feats = prosody.prosody_features(y_seg, seg["text"])
            neg = sentiment.negativity(seg["text"])
            if neg is None:
                sentiment_unavailable = True
            feats["sentiment_neg"] = neg
            enriched.append({**seg, **feats})
        scores = scoring.segment_stress_scores(enriched)
        for seg, score in zip(enriched, scores):
            seg["stress_score"] = score
        call_score = scoring.call_stress_score(scores)

        price = ret.post_call_returns(tick, cdate)
        result = {
            "ticker": tick,
            "call_date": cdate.isoformat(),
            "stress_score": call_score,
            "sentiment_unavailable": sentiment_unavailable,
            "segments": enriched,
            "returns": price,
        }
        ANALYSES.append(result)
        return result
    finally:
        os.unlink(tmp_path)


@app.get("/api/backtest")
def backtest() -> dict:
    rows = [
        {"ticker": a["ticker"], "call_date": a["call_date"],
         "stress_score": a["stress_score"],
         "return_1d_pct": a["returns"].get("return_1d_pct"),
         "return_5d_pct": a["returns"].get("return_5d_pct")}
        for a in ANALYSES
    ]
    usable = [r for r in rows
              if r["stress_score"] is not None and r["return_5d_pct"] is not None]
    r = scoring.pearson([u["stress_score"] for u in usable],
                        [u["return_5d_pct"] for u in usable])
    note = ("n < 10: too few calls to conclude anything about prediction. "
            "This correlation is descriptive, not evidence.")
    if len(usable) >= 10:
        note = ("n >= 10: still a small sample. Correlation is not causation; "
                "do not trade on it.")
    return {"n_calls": len(rows), "n_usable": len(usable),
            "correlation_stress_vs_return_5d": r, "note": note, "rows": rows}
