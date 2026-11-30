"""Prosody features on fixed synthetic fixtures (no models, no network)."""
import numpy as np
import soundfile as sf

from app.prosody import load_audio, prosody_features

SR = 16000


def _sine_wav(path, freq=220.0, seconds=2.0):
    # Harmonic complex tone, not a pure sine: librosa.pyin octave-errors
    # on pure sines (locks onto f0/2). Speech has harmonics, so the
    # fixture does too (fundamental + 2nd/3rd harmonics).
    t = np.arange(int(SR * seconds)) / SR
    sig = (0.5 * np.sin(2 * np.pi * freq * t)
           + 0.25 * np.sin(2 * np.pi * 2 * freq * t)
           + 0.125 * np.sin(2 * np.pi * 3 * freq * t))
    sf.write(path, sig, SR)


def _silence_wav(path, seconds=1.0):
    sf.write(path, np.zeros(int(SR * seconds)), SR)


def test_sine_tone_pitch_and_energy(tmp_path):
    p = tmp_path / "tone.wav"
    _sine_wav(p)
    y = load_audio(str(p))
    f = prosody_features(y, "hello world this is a test")
    assert f["f0_mean"] is not None and abs(f["f0_mean"] - 220.0) < 10.0
    assert f["f0_std"] is not None and f["f0_std"] < 10.0
    assert f["pause_ratio"] == 0.0
    assert f["energy_mean"] > 0.1
    # 6 words in 2 s -> 180 wpm
    assert abs(f["speech_rate_wpm"] - 180.0) < 1.0


def test_silence_is_all_pause_no_pitch(tmp_path):
    p = tmp_path / "silence.wav"
    _silence_wav(p)
    y = load_audio(str(p))
    f = prosody_features(y, "")
    assert f["f0_mean"] is None and f["f0_std"] is None
    assert f["pause_ratio"] == 1.0
    assert f["energy_mean"] == 0.0
