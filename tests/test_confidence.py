import pytest

from app.services.confidence import compute_confidence, get_confidence_band, should_fallback
from app.models.schemas import ConfidenceBand


def test_high_confidence():
    score = compute_confidence([0.95, 0.90, 0.88], 0.92, 0.95)
    assert score >= 0.80
    assert get_confidence_band(score) == ConfidenceBand.HIGH
    assert not should_fallback(score)


def test_medium_confidence():
    score = compute_confidence([0.70, 0.68, 0.65], 0.72, 0.70)
    assert 0.65 <= score < 0.80
    assert get_confidence_band(score) == ConfidenceBand.MEDIUM
    assert not should_fallback(score)


def test_low_confidence():
    score = compute_confidence([0.40, 0.35, 0.30], 0.38, 0.40)
    assert score < 0.65
    assert get_confidence_band(score) == ConfidenceBand.LOW
    assert should_fallback(score)


def test_confidence_clamped():
    score = compute_confidence([1.0, 1.0, 1.0], 1.0, 1.0)
    assert score <= 1.0

    score = compute_confidence([0.0, 0.0, 0.0], 0.0, 0.0)
    assert score >= 0.0


def test_confidence_weights():
    # Known values: 0.35*0.8 + 0.35*0.8 + 0.30*0.8 = 0.8
    score = compute_confidence([0.8, 0.8, 0.8], 0.8, 0.8)
    assert abs(score - 0.8) < 0.01
