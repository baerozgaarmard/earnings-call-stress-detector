"""Stress score: a documented heuristic, NOT a validated clinical measure.

Each raw signal maps to a 0-100 sub-score on a FIXED, documented scale
(no within-call z-scoring — that made the call mean identically 50.0):
- pitch variability: f0_std / 50 Hz, capped at 1 (50 Hz std = max)
- rate deviation: |wpm - 150| / 60, capped at 1 (150 wpm conversational
  baseline; 60 wpm off in either direction = max)
- pause ratio: pause_ratio / 0.5, capped at 1 (half the segment silent = max)
- FinBERT negativity: P(negative) * 100

segment score = weighted mean of the available sub-scores (weights 0.25
each, renormalised when FinBERT is unavailable). Call score = mean of
segment scores. The scales are explicit starting points, not fitted data.
"""
from __future__ import annotations

import math
import statistics

WEIGHTS = {
    "pitch_var": 0.25,
    "rate_dev": 0.25,
    "pause": 0.25,
    "sentiment_neg": 0.25,
}
WPM_BASELINE = 150.0
WPM_MAX_DEV = 60.0
F0_STD_MAX = 50.0
PAUSE_MAX = 0.5


def _clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


def sub_scores(f: dict) -> dict[str, float | None]:
    """0-100 sub-scores for one segment's features."""
    pitch = (_clamp01(f["f0_std"] / F0_STD_MAX) * 100.0
             if f.get("f0_std") is not None else None)
    rate = _clamp01(abs(f["speech_rate_wpm"] - WPM_BASELINE) / WPM_MAX_DEV) * 100.0
    pause = _clamp01(f["pause_ratio"] / PAUSE_MAX) * 100.0
    neg = (f["sentiment_neg"] * 100.0
           if f.get("sentiment_neg") is not None else None)
    return {"pitch_var": pitch, "rate_dev": rate, "pause": pause,
            "sentiment_neg": neg}


def segment_stress_scores(features: list[dict]) -> list[float]:
    """features: per-segment dicts with f0_std, speech_rate_wpm, pause_ratio,
    sentiment_neg (0-1, may be None if FinBERT unavailable). Returns one
    0-100 score per segment."""
    scores = []
    for f in features:
        subs = sub_scores(f)
        available = {k: v for k, v in subs.items() if v is not None}
        if not available:
            scores.append(50.0)
            continue
        wsum = sum(WEIGHTS[k] for k in available)
        scores.append(round(
            sum(WEIGHTS[k] * v for k, v in available.items()) / wsum, 1))
    return scores


def call_stress_score(segment_scores: list[float]) -> float | None:
    if not segment_scores:
        return None
    return round(statistics.mean(segment_scores), 1)


def pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson r; None when undefined (n < 2 or zero variance)."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    if den == 0:
        return None
    return round(num / den, 3)
