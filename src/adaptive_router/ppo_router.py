"""Stable-Baselines3 PPO adapter implementing the common router interface."""

from typing import Any, Dict, Optional

import numpy as np

from .data import PredictionRecord
from .features import extract_features
from .routers import BaseRouter


class StableBaselinesPpoRouter(BaseRouter):
    name = "rl_ppo"
    requires_small_probe = True

    def __init__(
        self,
        model,
        lambda_large: Optional[float] = None,
        lambda_latency: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.model = model
        self.lambda_large = lambda_large
        self.lambda_latency = lambda_latency
        self.seed = seed

    def route(self, record: PredictionRecord) -> int:
        observation = np.asarray(extract_features(record), dtype=np.float32)
        action, _ = self.model.predict(observation, deterministic=True)
        return int(np.asarray(action).item())

    def metadata(self) -> Dict[str, Any]:
        return {
            "router": self.name,
            "lambda_large": self.lambda_large,
            "lambda_latency": self.lambda_latency,
            "seed": self.seed,
        }

    @classmethod
    def load(
        cls,
        path: str,
        lambda_large: Optional[float] = None,
        lambda_latency: Optional[float] = None,
        seed: Optional[int] = None,
        device: str = "cpu",
    ) -> "StableBaselinesPpoRouter":
        from stable_baselines3 import PPO

        model = PPO.load(path, device=device)
        return cls(model, lambda_large=lambda_large, lambda_latency=lambda_latency, seed=seed)

