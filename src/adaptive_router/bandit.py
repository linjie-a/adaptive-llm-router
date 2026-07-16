"""A lightweight policy-gradient contextual bandit for offline routing caches."""

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from .data import PredictionRecord
from .features import FEATURE_NAMES, extract_features
from .reward import RewardConfig, compute_reward
from .routers import BaseRouter


def _sigmoid(value: float) -> float:
    clipped = max(min(value, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-clipped))


class PolicyGradientBanditRouter(BaseRouter):
    """Binary contextual policy trained with a REINFORCE-style update."""

    name = "rl_bandit"
    requires_small_probe = True

    def __init__(
        self,
        weights: Optional[Iterable[float]] = None,
        bias: float = 0.0,
        probability_threshold: float = 0.5,
        reward_config: Optional[RewardConfig] = None,
    ) -> None:
        initial = list(weights) if weights is not None else [0.0] * len(FEATURE_NAMES)
        if len(initial) != len(FEATURE_NAMES):
            raise ValueError("weights must match the feature dimension")
        self.weights = np.asarray(initial, dtype=np.float64)
        self.bias = float(bias)
        self.probability_threshold = float(probability_threshold)
        self.reward_config = reward_config or RewardConfig()
        self.training_history = []  # type: List[float]

    def escalation_probability(self, record: PredictionRecord) -> float:
        features = np.asarray(extract_features(record), dtype=np.float64)
        return _sigmoid(float(np.dot(self.weights, features) + self.bias))

    def route(self, record: PredictionRecord) -> int:
        return int(self.escalation_probability(record) >= self.probability_threshold)

    def fit(
        self,
        records: Iterable[PredictionRecord],
        epochs: int = 80,
        learning_rate: float = 0.04,
        baseline_momentum: float = 0.95,
        seed: int = 42,
    ) -> "PolicyGradientBanditRouter":
        rows = list(records)
        if not rows:
            raise ValueError("At least one training record is required")
        if epochs <= 0 or learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        if not 0.0 <= baseline_momentum < 1.0:
            raise ValueError("baseline_momentum must be in [0, 1)")

        rng = random.Random(seed)
        baseline = 0.0
        indices = list(range(len(rows)))
        self.training_history = []

        for _ in range(epochs):
            rng.shuffle(indices)
            epoch_reward = 0.0
            for index in indices:
                record = rows[index]
                features = np.asarray(extract_features(record), dtype=np.float64)
                probability = _sigmoid(float(np.dot(self.weights, features) + self.bias))
                action = int(rng.random() < probability)
                reward = compute_reward(record, action, self.reward_config)
                advantage = reward - baseline
                score = action - probability
                self.weights += learning_rate * advantage * score * features
                self.bias += learning_rate * advantage * score
                baseline = baseline_momentum * baseline + (1.0 - baseline_momentum) * reward
                epoch_reward += reward
            self.training_history.append(epoch_reward / len(rows))
        return self

    def metadata(self) -> Dict[str, Any]:
        return {
            "router": self.name,
            "lambda_large": self.reward_config.lambda_large,
            "lambda_latency": self.reward_config.lambda_latency,
            "probability_threshold": self.probability_threshold,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "router_type": self.name,
            "feature_names": FEATURE_NAMES,
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "probability_threshold": self.probability_threshold,
            "reward_config": {
                "correctness_reward": self.reward_config.correctness_reward,
                "lambda_large": self.reward_config.lambda_large,
                "lambda_latency": self.reward_config.lambda_latency,
                "latency_reference_ms": self.reward_config.latency_reference_ms,
            },
            "training_history": self.training_history,
        }

    def save(self, path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "PolicyGradientBanditRouter":
        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if value.get("feature_names") != FEATURE_NAMES:
            raise ValueError("Checkpoint features do not match the current extractor")
        reward_config = RewardConfig(**value["reward_config"])
        router = cls(
            weights=value["weights"],
            bias=value["bias"],
            probability_threshold=value["probability_threshold"],
            reward_config=reward_config,
        )
        router.training_history = list(value.get("training_history", []))
        return router


def _fitted_features(record: PredictionRecord) -> np.ndarray:
    base = extract_features(record)
    confidence = base[1]
    entropy = base[2]
    return np.asarray(
        [1.0] + base + [confidence * confidence, entropy * entropy, confidence * entropy],
        dtype=np.float64,
    )


class FittedQBanditRouter(BaseRouter):
    """One-step fitted-Q router using cached counterfactual rewards for both actions."""

    name = "rl_fitted_q"
    requires_small_probe = True

    def __init__(
        self,
        weights: Optional[Iterable[float]] = None,
        reward_config: Optional[RewardConfig] = None,
        l2: float = 0.01,
        action_margin: float = 0.0,
    ) -> None:
        dimension = 1 + len(FEATURE_NAMES) + 3
        initial = list(weights) if weights is not None else [0.0] * dimension
        if len(initial) != dimension:
            raise ValueError("weights must match fitted-Q feature dimension")
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        self.weights = np.asarray(initial, dtype=np.float64)
        self.reward_config = reward_config or RewardConfig()
        self.l2 = float(l2)
        self.action_margin = float(action_margin)
        self.training_history = []  # type: List[float]

    def predicted_advantage(self, record: PredictionRecord) -> float:
        return float(np.dot(self.weights, _fitted_features(record)))

    def route(self, record: PredictionRecord) -> int:
        return int(self.predicted_advantage(record) > self.action_margin)

    def fit(self, records: Iterable[PredictionRecord]) -> "FittedQBanditRouter":
        rows = list(records)
        if not rows:
            raise ValueError("At least one training record is required")
        design = np.stack([_fitted_features(record) for record in rows])
        advantages = np.asarray(
            [
                compute_reward(record, 1, self.reward_config)
                - compute_reward(record, 0, self.reward_config)
                for record in rows
            ],
            dtype=np.float64,
        )
        penalty = np.eye(design.shape[1], dtype=np.float64) * self.l2
        penalty[0, 0] = 0.0
        self.weights = np.linalg.solve(design.T @ design + penalty, design.T @ advantages)
        chosen_rewards = [
            compute_reward(record, self.route(record), self.reward_config) for record in rows
        ]
        self.training_history = [float(np.mean(chosen_rewards))]
        return self

    def metadata(self) -> Dict[str, Any]:
        return {
            "router": self.name,
            "lambda_large": self.reward_config.lambda_large,
            "lambda_latency": self.reward_config.lambda_latency,
            "l2": self.l2,
            "action_margin": self.action_margin,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "router_type": self.name,
            "feature_names": ["intercept"] + FEATURE_NAMES + ["confidence_sq", "entropy_sq", "confidence_entropy"],
            "weights": self.weights.tolist(),
            "l2": self.l2,
            "action_margin": self.action_margin,
            "reward_config": {
                "correctness_reward": self.reward_config.correctness_reward,
                "lambda_large": self.reward_config.lambda_large,
                "lambda_latency": self.reward_config.lambda_latency,
                "latency_reference_ms": self.reward_config.latency_reference_ms,
            },
            "training_history": self.training_history,
        }

    def save(self, path: str) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "FittedQBanditRouter":
        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        router = cls(
            weights=value["weights"],
            reward_config=RewardConfig(**value["reward_config"]),
            l2=value.get("l2", 0.01),
            action_margin=value.get("action_margin", 0.0),
        )
        router.training_history = list(value.get("training_history", []))
        return router


def load_bandit_router(path: str) -> BaseRouter:
    with Path(path).open("r", encoding="utf-8") as handle:
        router_type = json.load(handle).get("router_type")
    if router_type == PolicyGradientBanditRouter.name:
        return PolicyGradientBanditRouter.load(path)
    if router_type == FittedQBanditRouter.name:
        return FittedQBanditRouter.load(path)
    raise ValueError("Unsupported router checkpoint type: {}".format(router_type))
