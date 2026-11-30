"""FinBERT mapping on fixed probabilities; the real model only in integration."""
import os

import pytest

from app.sentiment import negativity_from_probs

REAL_MODELS = os.environ.get("ECSD_REAL_MODELS") == "1"


def test_negativity_uses_p_negative_only():
    assert negativity_from_probs(
        {"negative": 0.8, "neutral": 0.15, "positive": 0.05}) == 0.8
    assert negativity_from_probs(
        {"negative": 0.02, "neutral": 0.08, "positive": 0.9}) == 0.02


@pytest.mark.skipif(not REAL_MODELS, reason="needs FinBERT download (~440 MB)")
def test_real_finbert_negative_text_scores_high():
    from app.sentiment import finbert_probs

    probs = finbert_probs(
        "The company faces significant headwinds, declining margins, "
        "and we are cutting guidance for the full year.")
    assert probs["negative"] > 0.5
    assert abs(sum(probs.values()) - 1.0) < 0.01
