import numpy as np
import pytest

from adaptive_router.data import PredictionRecord
from adaptive_router.rl_env import CachedRoutingEnv


def test_environment_runs_one_cached_episode():
    rows = [
        PredictionRecord("1", "train", "A", "A", "A", 0.9, 0.2, 10, 2, 4, 10.0, 20.0),
        PredictionRecord("2", "train", "B", "C", "B", 0.2, 1.2, 30, 3, 5, 12.0, 24.0),
    ]
    env = CachedRoutingEnv(rows, shuffle=False)
    observation, info = env.reset(seed=7)
    assert observation.shape == (4,)
    assert info["sample_id"] == "1"
    _, reward, terminated, truncated, info = env.step(0)
    assert reward > 0
    assert not terminated
    assert not truncated
    final_observation, _, terminated, truncated, info = env.step(1)
    assert terminated
    assert not truncated
    assert np.allclose(final_observation, np.zeros(4))
    with pytest.raises(RuntimeError):
        env.step(0)

