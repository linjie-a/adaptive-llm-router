"""Shared structures for model backends added in the real-inference phase."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ModelPrediction:
    prediction: str
    confidence: Optional[float]
    entropy: Optional[float]
    output_tokens: int
    latency_ms: float

    def validate(self) -> None:
        if not self.prediction:
            raise ValueError("prediction cannot be empty")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.entropy is not None and self.entropy < 0.0:
            raise ValueError("entropy must be non-negative")
        if self.output_tokens < 0 or self.latency_ms < 0.0:
            raise ValueError("tokens and latency must be non-negative")

