"""Configuration helpers with explicit defaults and recursive overrides."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml


DEFAULT_CONFIG = {
    "experiment": {"seed": 42, "train_split": "train", "evaluation_split": "test"},
    "data": {"predictions_path": "data/predictions/demo_predictions.jsonl"},
    "cost": {"small_model_units": 1.0, "large_model_units": 3.0},
    "routing": {
        "threshold_metric": "confidence",
        "threshold_values": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    },
    "reward": {
        "correctness_reward": 1.0,
        "lambda_large_values": [0.05, 0.15, 0.3],
        "lambda_latency": 0.05,
        "latency_reference_ms": 500.0,
    },
    "bandit": {
        "algorithm": "fitted_q",
        "l2": 0.01,
        "epochs": 80,
        "learning_rate": 0.04,
        "baseline_momentum": 0.95,
        "probability_threshold": 0.5,
    },
}


def _deep_update(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str = "configs/default.yaml") -> Dict[str, Any]:
    """Load YAML configuration and fill omitted values from stable defaults."""
    config = deepcopy(DEFAULT_CONFIG)
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError("Configuration file not found: {}".format(config_path))
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Top-level YAML configuration must be a mapping")
    return _deep_update(config, loaded)
