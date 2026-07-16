import pytest

from adaptive_router.data import PredictionRecord
from adaptive_router.metrics import evaluate_router
from adaptive_router.routers import AlwaysLargeRouter, AlwaysSmallRouter, ThresholdRouter


def records():
    return [
        PredictionRecord("1", "test", "A", "A", "A", 0.8, 0.4, 20, 2, 10, 10.0, 100.0),
        PredictionRecord("2", "test", "B", "C", "B", 0.2, 1.2, 40, 4, 20, 20.0, 200.0),
    ]


def test_always_small_metrics():
    result = evaluate_router(records(), AlwaysSmallRouter())
    assert result.accuracy == pytest.approx(0.5)
    assert result.escalation_rate == pytest.approx(0.0)
    assert result.average_latency_ms == pytest.approx(15.0)
    assert result.average_output_tokens == pytest.approx(3.0)
    assert result.normalized_compute_cost == pytest.approx(1.0 / 3.0)


def test_always_large_does_not_pay_small_probe_cost():
    result = evaluate_router(records(), AlwaysLargeRouter())
    assert result.accuracy == pytest.approx(1.0)
    assert result.escalation_rate == pytest.approx(1.0)
    assert result.average_latency_ms == pytest.approx(150.0)
    assert result.average_output_tokens == pytest.approx(15.0)
    assert result.normalized_compute_cost == pytest.approx(1.0)


def test_threshold_router_includes_probe_cost_when_escalating():
    result = evaluate_router(records(), ThresholdRouter(0.5))
    assert result.accuracy == pytest.approx(1.0)
    assert result.escalation_rate == pytest.approx(0.5)
    assert result.average_latency_ms == pytest.approx(115.0)
    assert result.average_output_tokens == pytest.approx(13.0)
    assert result.normalized_compute_cost == pytest.approx(5.0 / 6.0)
