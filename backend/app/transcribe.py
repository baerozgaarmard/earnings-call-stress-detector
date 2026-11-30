"""Whisper transcription via faster-whisper (local, CPU).

Model: tiny (39M params, ~75 MB) — the smallest that still transcribes
real speech; base is available by changing MODEL. int8 compute keeps CPU
RAM low. If the model cannot be downloaded or the audio has no speech,
callers get ModelUnavailable / no segments — never hallucinated text.
"""
from __future__ import annotations

MODEL = "tiny"

_model = None


class ModelUnavailable(Exception):
    pass


def _load():
    global _model
    if _model is not None:
        return _model
    try:
        from faster_whisper import WhisperModel

        _model = WhisperModel(MODEL, device="cpu", compute_type="int8")
        return _model
    except Exception as e:  # noqa: BLE001 - surfaced as ModelUnavailable
        raise ModelUnavailable(f"Whisper could not be loaded: {e}") from e


def transcribe(path: str) -> list[dict]:
    """Returns [{start, end, text}] segments (VAD-filtered).

    The audio is decoded with librosa first and passed to Whisper as a
    float array: faster-whisper 1.2.1 calls av.open(..., metadata_errors=...)
    which PyAV >= 15 removed, so its built-in file decoding is broken
    with the av 19 wheel pip resolves to. Decoding here avoids that
    entirely (and keeps the 16 kHz mono contract explicit).
    """
    import librosa
    import numpy as np

    model = _load()
    y, _ = librosa.load(path, sr=16000, mono=True)
    segments, _ = model.transcribe(np.asarray(y, dtype=np.float32),
                                   vad_filter=True)
    out = []
    for s in segments:
        text = s.text.strip()
        if text:
            out.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": text})
    return out
