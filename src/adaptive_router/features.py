"""Stable feature extraction shared by the bandit and Gymnasium environment."""

import math
from typing import List

from .data import PredictionRecord


FEATURE_NAMES = [
    "question_length_norm",
    "small_confidence",
    "small_entropy_norm",
    "small_output_tokens_norm",
]


def extract_features(record: PredictionRecord) -> List[float]:
    return [
        min(float(record.question_length) / 512.0, 1.0),
        float(record.small_confidence),
        min(float(record.small_entropy) / max(math.log(record.num_choices), 1e-8), 1.0),
        min(float(record.small_output_tokens) / 128.0, 1.0),
    ]
