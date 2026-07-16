"""Gymnasium-compatible environment over precomputed prediction records."""

import random
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .data import PredictionRecord
from .features import FEATURE_NAMES, extract_features
from .reward import RewardConfig, compute_reward

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # Core logic remains testable before optional dependencies are installed.
    gym = None
    spaces = None


_EnvBase = gym.Env if gym is not None else object


class CachedRoutingEnv(_EnvBase):
    metadata = {"render_modes": []}

    def __init__(
        self,
        records: Iterable[PredictionRecord],
        reward_config: Optional[RewardConfig] = None,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        if not self.records:
            raise ValueError("At least one record is required")
        self.reward_config = reward_config or RewardConfig()
        self.shuffle = shuffle
        self.seed_value = seed
        self._rng = random.Random(seed)
        self._order = list(range(len(self.records)))
        self._position = 0
        self._done = False
        if spaces is not None:
            self.action_space = spaces.Discrete(2)
            self.observation_space = spaces.Box(
                low=np.zeros(len(FEATURE_NAMES), dtype=np.float32),
                high=np.ones(len(FEATURE_NAMES), dtype=np.float32),
                dtype=np.float32,
            )

    def _observation(self) -> np.ndarray:
        record = self.records[self._order[self._position]]
        return np.asarray(extract_features(record), dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if gym is not None:
            super().reset(seed=seed)
        if seed is not None:
            self._rng = random.Random(seed)
        self._order = list(range(len(self.records)))
        if self.shuffle:
            self._rng.shuffle(self._order)
        self._position = 0
        self._done = False
        record = self.records[self._order[self._position]]
        return self._observation(), {"sample_id": record.sample_id}

    def step(self, action: int):
        if self._done:
            raise RuntimeError("Episode is complete; call reset() before step()")
        action = int(action)
        if action not in {0, 1}:
            raise ValueError("action must be 0 or 1")
        record = self.records[self._order[self._position]]
        reward = compute_reward(record, action, self.reward_config)
        chosen_correct = record.large_correct if action == 1 else record.small_correct
        info = {
            "sample_id": record.sample_id,
            "action": action,
            "correct": bool(chosen_correct),
            "escalated": bool(action),
        }

        self._position += 1
        terminated = self._position >= len(self.records)
        self._done = terminated
        if terminated:
            observation = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        else:
            observation = self._observation()
        return observation, float(reward), terminated, False, info

