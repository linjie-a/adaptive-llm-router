"""Deterministic baseline routers."""

from typing import Any, Dict

from .data import PredictionRecord


class BaseRouter:
    name = "base"
    requires_small_probe = True

    def route(self, record: PredictionRecord) -> int:
        raise NotImplementedError

    def metadata(self) -> Dict[str, Any]:
        return {"router": self.name}


class AlwaysSmallRouter(BaseRouter):
    name = "always_small"
    requires_small_probe = True

    def route(self, record: PredictionRecord) -> int:
        return 0


class AlwaysLargeRouter(BaseRouter):
    name = "always_large"
    requires_small_probe = False

    def route(self, record: PredictionRecord) -> int:
        return 1


class ThresholdRouter(BaseRouter):
    name = "threshold"
    requires_small_probe = True

    def __init__(self, threshold: float, metric: str = "confidence") -> None:
        if metric not in {"confidence", "entropy"}:
            raise ValueError("metric must be 'confidence' or 'entropy'")
        self.threshold = float(threshold)
        self.metric = metric

    def route(self, record: PredictionRecord) -> int:
        if self.metric == "confidence":
            return int(record.small_confidence < self.threshold)
        return int(record.small_entropy > self.threshold)

    def metadata(self) -> Dict[str, Any]:
        return {"router": self.name, "threshold": self.threshold, "metric": self.metric}

