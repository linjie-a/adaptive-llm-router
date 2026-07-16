"""Core routing metrics computed from cached predictions."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional

from .data import PredictionRecord
from .routers import BaseRouter


@dataclass(frozen=True)
class MetricSummary:
    router: str
    sample_count: int
    accuracy: float
    escalation_rate: float
    average_latency_ms: float
    average_output_tokens: float
    normalized_compute_cost: float
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        metadata = result.pop("metadata") or {}
        result.update(metadata)
        return result


def evaluate_router(
    records: Iterable[PredictionRecord],
    router: BaseRouter,
    small_model_cost: float = 1.0,
    large_model_cost: float = 3.0,
) -> MetricSummary:
    rows = list(records)
    if not rows:
        raise ValueError("At least one record is required for evaluation")

    correct = 0
    escalations = 0
    total_latency_ms = 0.0
    total_output_tokens = 0
    total_compute_cost = 0.0
    if small_model_cost <= 0 or large_model_cost <= 0:
        raise ValueError("model cost units must be positive")

    for record in rows:
        action = int(router.route(record))
        if action not in {0, 1}:
            raise ValueError("Router actions must be 0 (small) or 1 (large)")
        escalations += action
        if action == 0:
            correct += int(record.small_correct)
            total_latency_ms += record.small_latency_ms
            total_output_tokens += record.small_output_tokens
            total_compute_cost += small_model_cost
        else:
            correct += int(record.large_correct)
            total_latency_ms += record.large_latency_ms
            total_output_tokens += record.large_output_tokens
            total_compute_cost += large_model_cost
            if router.requires_small_probe:
                total_latency_ms += record.small_latency_ms
                total_output_tokens += record.small_output_tokens
                total_compute_cost += small_model_cost

    count = len(rows)
    return MetricSummary(
        router=router.name,
        sample_count=count,
        accuracy=correct / count,
        escalation_rate=escalations / count,
        average_latency_ms=total_latency_ms / count,
        average_output_tokens=total_output_tokens / count,
        normalized_compute_cost=(total_compute_cost / count) / large_model_cost,
        metadata=router.metadata(),
    )
