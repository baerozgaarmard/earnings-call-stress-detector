"""Prosody features per transcript segment, computed with librosa.

Definitions (all per segment, audio at 16 kHz mono):
- f0_mean / f0_std: fundamental-frequency mean and std from librosa.pyin
  (human speech range 50-400 Hz). Voiced frames only; NaN frames dropped.
- speech_rate_wpm: words in the Whisper segment text / segment minutes.
- pause_ratio: fraction of 20 ms frames whose RMS is below 2% of the
  segment's peak RMS (relative threshold, so it survives volume changes).
- energy_mean: mean RMS amplitude of the segment.

A segment with no voiced frames gets f0 None (not a fabricated 0).
"""
from __future__ import annotations

import numpy as np
import librosa

SR = 16000
FMIN = 50.0
FMAX = 400.0
# shortcut: fixed 20 ms frames / 2% relative RMS threshold are heuristics,
# not calibrated per-speaker values; revisit if a labelled corpus exists.
FRAME_LEN = int(0.02 * SR)
PAUSE_REL_THRESHOLD = 0.02


def load_audio(path: str) -> np.ndarray:
    """Load any librosa-readable audio file as 16 kHz mono float32."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    return np.asarray(y, dtype=np.float32)


def segment_audio(y: np.ndarray, start: float, end: float) -> np.ndarray:
    return y[int(start * SR):int(end * SR)]


def prosody_features(y_seg: np.ndarray, text: str) -> dict:
    """Prosody features for one audio segment and its transcript text."""
    duration = len(y_seg) / SR
    words = len(text.split())
    speech_rate_wpm = (words / duration * 60.0) if duration > 0 else 0.0

    if len(y_seg) == 0:
        return {
            "f0_mean": None, "f0_std": None, "speech_rate_wpm": round(speech_rate_wpm, 1),
            "pause_ratio": 1.0, "energy_mean": 0.0, "duration_s": 0.0,
        }

    rms = librosa.feature.rms(y=y_seg, frame_length=FRAME_LEN, hop_length=FRAME_LEN)[0]
    peak = float(np.max(rms)) if len(rms) else 0.0
    pause_ratio = float(np.mean(rms < PAUSE_REL_THRESHOLD * peak)) if peak > 0 else 1.0
    energy_mean = float(np.mean(rms))

    f0, _, _ = librosa.pyin(y_seg, fmin=FMIN, fmax=FMAX, sr=SR,
                            frame_length=2048, hop_length=512)
    voiced = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    if len(voiced) == 0:
        f0_mean, f0_std = None, None
    else:
        f0_mean, f0_std = float(np.mean(voiced)), float(np.std(voiced))

    return {
        "f0_mean": (round(f0_mean, 1) if f0_mean is not None else None),
        "f0_std": (round(f0_std, 1) if f0_std is not None else None),
        "speech_rate_wpm": round(speech_rate_wpm, 1),
        "pause_ratio": round(pause_ratio, 3),
        "energy_mean": round(energy_mean, 4),
        "duration_s": round(duration, 2),
    }
