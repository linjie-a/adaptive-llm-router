from adaptive_router.bandit import FittedQBanditRouter
from adaptive_router.data import PredictionRecord
from adaptive_router.reward import RewardConfig


def test_fitted_q_learns_to_escalate_low_confidence_examples():
    rows = []
    for index in range(20):
        low_confidence = index < 10
        rows.append(
            PredictionRecord(
                str(index),
                "train",
                "A",
                "B" if low_confidence else "A",
                "A",
                0.2 if low_confidence else 0.9,
                1.2 if low_confidence else 0.2,
                30,
                1,
                1,
                10.0,
                20.0,
            )
        )
    router = FittedQBanditRouter(
        reward_config=RewardConfig(lambda_large=0.1, lambda_latency=0.0),
        l2=0.01,
    ).fit(rows)
    assert router.route(rows[0]) == 1
    assert router.route(rows[-1]) == 0

