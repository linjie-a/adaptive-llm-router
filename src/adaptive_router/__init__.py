"""Adaptive routing over cached small/large model predictions."""

from .data import PredictionRecord, load_jsonl, save_jsonl
from .metrics import MetricSummary, evaluate_router
from .routers import AlwaysLargeRouter, AlwaysSmallRouter, ThresholdRouter

__all__ = [
    "PredictionRecord",
    "load_jsonl",
    "save_jsonl",
    "MetricSummary",
    "evaluate_router",
    "AlwaysLargeRouter",
    "AlwaysSmallRouter",
    "ThresholdRouter",
]

__version__ = "0.1.0"

