<div align="center">

<!-- Header -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:3d0000,100:e5383b&height=210&section=header&text=Earnings%20Call%20Stress%20Detector&fontColor=ffffff&fontSize=34&fontAlignY=35&desc=How%20Nervous%20Does%20the%20CEO%20Sound%3F&descAlignY=57&animation=fadeIn" width="100%" alt="Earnings Call Stress Detector" />

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=20&pause=1000&color=E5383B&center=true&vCenter=true&width=680&lines=Whisper+%2B+librosa+%2B+FinBERT+on+real+calls;Stress+49.8+%E2%80%94+AAPL+fell+0.67%25+next+day;Backtest+honest%3A+n%3D1%2C+too+few+to+conclude;Never+a+trading+signal" alt="Typing SVG" />
</a>

<br />

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Whisper-tiny-1f2937?style=for-the-badge" alt="Whisper tiny" />
  <img src="https://img.shields.io/badge/FinBERT-ProsusAI-EE4C2C?style=for-the-badge" alt="FinBERT ProsusAI" />
  <img src="https://img.shields.io/badge/React-61DAFB?style=for-the-badge&logo=react&logoColor=black" alt="React" />
  <img src="https://img.shields.io/badge/Tests-18%2F18_passing-22c55e?style=for-the-badge" alt="Tests 18/18 passing" />
  <img src="https://img.shields.io/badge/License-MIT-1f2937?style=for-the-badge" alt="License MIT" />
</p>

<h5><i>⚡️ Fast prototypes, production-grade craft, zero boilerplate. The best code is the code that ships. ⚡️</i></h5>

</div>

### 🚀 Live demo

**[earnings-call-stress-detector-front.vercel.app](https://earnings-call-stress-detector-front.vercel.app)** — the UI, hosted on Vercel. Transcription (Whisper) and scoring (FinBERT) run in the FastAPI backend on your machine, so the hosted UI loads but analysis needs the backend — clone the repo and follow **Run it** below. Want the whole app live, not just the UI? The backend needs Whisper + FinBERT (torch, ~1 GB of models), so it needs a host that runs heavy long-lived containers — Railway or Render can do it, but the deploy is big and cold starts are slow; Vercel's serverless functions can't run it.

### 📸 Screenshots

![AAPL 2025-01-30 — stress 49.8, 5-day return −1.84%](docs/screenshots/analysis.png)

*Sample call is Piper TTS (synthetic voice, not a real CEO). The backtest honestly reports n=1 — too few calls to conclude anything.*

---

### 👋 About

```console
$ whoami
earnings call stress detector · fastapi + whisper + finbert · dehradun, in

$ focus --current
voice prosody · sentiment · post-call returns

$ cat /etc/motd
a nervous voice is data. what it predicts is still an open question.
```

Score how nervous a CEO sounds on an earnings call — and check whether it
predicted the stock's next move. Upload an audio clip, get a Whisper
transcript with per-segment stress scores (prosody + FinBERT sentiment),
and the ticker's real post-call returns. A backtest table accumulates every
call you analyse and reports the correlation honestly.

---

### ⚡ What is real, what is not

- **Real:** Whisper transcription (local, `tiny` model), librosa prosody
  features, FinBERT sentiment (`ProsusAI/finbert`), post-call returns from
  yfinance (Stooq CSV fallback). Every number on screen comes from one of
  those.
- **Synthetic, clearly labelled:** the bundled sample clip
  (`sample/sample_call.wav`, 37.5 s) is Piper TTS
  (`en_US-lessac-medium`) reading an earnings-style script. It is NOT a
  real CEO. Scores from it exercise the pipeline; they say nothing about
  Apple or any real executive. The wav is generated locally (see
  `sample/make_sample.sh`) and is not committed to the repo.
- **Heuristic, not a validated model:** the stress score maps each signal
  to 0–100 on a fixed, documented scale (pitch variability: f0_std/50 Hz;
  speech-rate deviation from a 150 wpm baseline, 60 wpm = max; pause
  ratio/0.5; FinBERT P(negative)×100) and takes the equal-weighted mean
  (0.25 each, renormalised if FinBERT is unavailable). The scales are an
  explicit starting point, not fitted to data. The backtest says plainly
  when `n` is too small to conclude anything — correlation is descriptive,
  not evidence, and never a trading signal.

---

### 📊 Verified end-to-end (2026-11-30)

Sample AAPL call (2025-01-30): stress **49.8**, return_1d **-0.67%**,
return_5d **-1.84%**. Backtest reports **n=1 — too few calls to conclude
anything**. That honesty is the feature.

---

### 🛠 Tech Stack

<div align="center">
  <img src="https://skillicons.dev/icons?i=python,fastapi,pytorch,react,ts,vite&perline=9" alt="Tech Stack" />
</div>

---

### ▶ Run it

Backend (Python 3.12, CPU-only; first run downloads Whisper tiny ~75 MB
and FinBERT ~440 MB from Hugging Face):

```bash
cd backend
python -m venv .venv
.venv/bin/pip install -r requirements.txt
# torch from the CPU index (default index serves CUDA wheels):
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Frontend (React + Vite; real Bklit UI charts + Motion):

```bash
cd frontend
npm install
npm run dev     # http://localhost:5173, proxies /api to :8001
```

Production build: `npm run build` (tsc + vite). The dev server and the
backend must both run; the frontend has no backend of its own.

To regenerate the bundled sample clip first:

```bash
cd sample && ./make_sample.sh   # Piper TTS, en_US-lessac-medium
```

---

### 🔌 API

- `GET /api/health` — `{status, whisper_model, finbert_model}`
- `POST /api/analyze` — multipart `file` (wav/mp3/m4a/flac/ogg, ≤100 MB),
  `ticker`, `call_date` (YYYY-MM-DD, not in the future). Returns the
  transcript segments with prosody + sentiment + stress score, the call
  score, and the 1-day / 5-day post-call returns.
- `GET /api/sample` — the bundled synthetic sample clip (wav).
- `GET /api/backtest` — all analysed calls, Pearson r of stress vs 5-day
  return, and an honest sample-size note.

Degradation is explicit: Whisper unavailable → 503, no fabricated
transcript. FinBERT unavailable → `sentiment_unavailable: true`, scores
use prosody only. No speech detected → 422. Unknown ticker / no trading
data → `null` returns with a reason, never invented prices.

---

### 🧪 Tests

```bash
cd backend
.venv/bin/python -m pytest tests/ -q
# 18 passed with real models (ECSD_REAL_MODELS=1); otherwise 17 passed,
# 1 skipped (real-FinBERT integration test)
```

Tests cover: prosody on fixed synthetic tone/silence fixtures, the score
formula on hand-computed inputs, return-window maths on fixed price
fixtures, FinBERT mapping on fixed probabilities, and the API with models
stubbed out.

---

### ⚠ Known limits (verified 2026-11-30)

- Whisper `tiny` on CPU: ~real-time or slower on long calls; use `base`
  in `app/transcribe.py` only if you accept the slower run.
- FinBERT + torch need ~1 GB RAM at load; on a small VM the first call
  is slow (model download + load).
- faster-whisper 1.2.1's built-in file decoding is broken with the PyAV 19
  wheel pip resolves (it calls `av.open(..., metadata_errors=...)`, removed
  in PyAV ≥ 15); `app/transcribe.py` decodes with librosa instead. See
  `backend/requirements.txt`.
- Bklit `ScatterChart` coerces x to dates (time-series chart), so the
  backtest uses grouped `BarChart`s instead of a scatter — the library has
  no numeric-x scatter.
- yfinance is occasionally rate-limited from this VM (bare curl returned
  429); the Stooq fallback covers it.
- Analyses live only in server memory; restarting the backend clears the
  backtest.
- Frontend bundle is ~574 kB minified (Bklit charts); chunk-size warning
  is expected.

---

<div align="center">
  <i>Built by <a href="https://github.com/baerozgaarmard">Ayush Bhatt</a> · Creative Engineer — Dehradun, IN</i>
</div>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:3d0000,100:e5383b&height=120&section=footer" width="100%" />
