import numpy as np

from adaptive_router.data import PredictionRecord
from adaptive_router.ppo_router import StableBaselinesPpoRouter


class StubModel:
    def predict(self, observation, deterministic=True):
        return np.asarray(1 if observation[1] < 0.5 else 0), None


def test_ppo_adapter_uses_shared_features():
    low = PredictionRecord("1", "test", "A", "B", "A", 0.2, 1.0, 20, 1, 1, 5.0, 10.0)
    high = PredictionRecord("2", "test", "A", "A", "A", 0.9, 0.1, 20, 1, 1, 5.0, 10.0)
    router = StableBaselinesPpoRouter(StubModel())
    assert router.route(low) == 1
    assert router.route(high) == 0

