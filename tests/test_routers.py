import pytest

from adaptive_router.data import PredictionRecord
from adaptive_router.reward import RewardConfig, compute_reward
from adaptive_router.routers import ThresholdRouter


RECORD = PredictionRecord("1", "test", "A", "B", "A", 0.3, 1.1, 50, 5, 12, 25.0, 100.0)


def test_confidence_threshold_escalates_low_confidence():
    assert ThresholdRouter(0.5, metric="confidence").route(RECORD) == 1


def test_entropy_threshold_escalates_high_entropy():
    assert ThresholdRouter(0.9, metric="entropy").route(RECORD) == 1


def test_reward_charges_large_model_and_sequential_latency():
    config = RewardConfig(lambda_large=0.2, lambda_latency=0.1, latency_reference_ms=125.0)
    assert compute_reward(RECORD, 1, config) == pytest.approx(0.7)
    assert compute_reward(RECORD, 0, config) == pytest.approx(-0.02)


def test_invalid_threshold_metric_fails_fast():
    with pytest.raises(ValueError):
        ThresholdRouter(0.5, metric="unknown")

