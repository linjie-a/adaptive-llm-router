"""Reward definition for cached one-step routing decisions."""

from dataclasses import dataclass
from typing import Iterable

from .data import PredictionRecord
from .routers import BaseRouter


@dataclass(frozen=True)
class RewardConfig:
    correctness_reward: float = 1.0
    lambda_large: float = 0.15
    lambda_latency: float = 0.05
    latency_reference_ms: float = 500.0

    def __post_init__(self) -> None:
        if self.latency_reference_ms <= 0:
            raise ValueError("latency_reference_ms must be positive")
        if self.lambda_large < 0 or self.lambda_latency < 0:
            raise ValueError("reward penalties must be non-negative")


def compute_reward(
    record: PredictionRecord,
    action: int,
    config: RewardConfig,
    small_probe_before_large: bool = True,
) -> float:
    if action not in {0, 1}:
        raise ValueError("action must be 0 (small) or 1 (large)")
    if action == 0:
        correct = record.small_correct
        latency_ms = record.small_latency_ms
    else:
        correct = record.large_correct
        latency_ms = record.large_latency_ms
        if small_probe_before_large:
            latency_ms += record.small_latency_ms
    normalized_latency = latency_ms / config.latency_reference_ms
    return (
        config.correctness_reward * float(correct)
        - config.lambda_large * float(action)
        - config.lambda_latency * normalized_latency
    )


def average_router_reward(
    records: Iterable[PredictionRecord], router: BaseRouter, config: RewardConfig
) -> float:
    rows = list(records)
    if not rows:
        raise ValueError("At least one record is required")
    return sum(
        compute_reward(record, int(router.route(record)), config, router.requires_small_probe)
        for record in rows
    ) / len(rows)
