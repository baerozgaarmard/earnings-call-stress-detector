"""Score formula on fixed inputs (hand-computed expectations).

Fixed scales: pitch = f0_std/50*100, rate = |wpm-150|/60*100,
pause = pause_ratio/0.5*100, neg = P(negative)*100; segment score is
the 0.25-weighted mean of the available sub-scores.
f0_std [10,20,30], wpm [100,120,140], pause [0.1,0.2,0.3], neg [0.1,0.5,0.9]:
  seg0: 0.25*(20 + 83.3 + 20 + 10) = 33.3
  seg1: 0.25*(40 + 50 + 40 + 50)   = 45.0
  seg2: 0.25*(60 + 16.7 + 60 + 90) = 56.7
  call mean = 45.0
"""
import pytest

from app.scoring import call_stress_score, pearson, segment_stress_scores

FEATURES = [
    {"f0_std": 10.0, "speech_rate_wpm": 100.0, "pause_ratio": 0.1, "sentiment_neg": 0.1},
    {"f0_std": 20.0, "speech_rate_wpm": 120.0, "pause_ratio": 0.2, "sentiment_neg": 0.5},
    {"f0_std": 30.0, "speech_rate_wpm": 140.0, "pause_ratio": 0.3, "sentiment_neg": 0.9},
]


def test_segment_scores_match_hand_computation():
    scores = segment_stress_scores(FEATURES)
    assert scores == pytest.approx([33.3, 45.0, 56.7], abs=0.2)


def test_call_score_is_mean_of_segments():
    assert call_stress_score(segment_stress_scores(FEATURES)) == pytest.approx(45.0, abs=0.2)


def test_single_segment_scores_on_its_own_features():
    assert segment_stress_scores(FEATURES[:1]) == pytest.approx([33.3], abs=0.2)


def test_missing_sentiment_renormalises_weights():
    feats = [dict(f, sentiment_neg=None) for f in FEATURES]
    scores = segment_stress_scores(feats)
    # seg0 without neg: 0.25*(20+83.3+20)/0.75 = 41.1
    assert scores[0] == pytest.approx(41.1, abs=0.2)
    assert all(0.0 <= s <= 100.0 for s in scores)


def test_missing_pitch_is_not_fabricated_as_zero():
    feats = [dict(f, f0_std=None) for f in FEATURES]
    scores = segment_stress_scores(feats)
    # seg0 without pitch: 0.25*(83.3+20+10)/0.75 = 37.8
    assert scores[0] == pytest.approx(37.8, abs=0.2)


def test_pearson_perfect_and_undefined():
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)
    assert pearson([5, 5, 5], [1, 2, 3]) is None
    assert pearson([1], [1]) is None
