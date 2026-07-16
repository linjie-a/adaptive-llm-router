"""Train offline contextual-bandit routers for three cost weights."""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.bandit import FittedQBanditRouter, PolicyGradientBanditRouter
from adaptive_router.config import load_config
from adaptive_router.data import load_jsonl
from adaptive_router.metrics import evaluate_router
from adaptive_router.reward import RewardConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input")
    parser.add_argument("--output", default="outputs/tables/rl_metrics.csv")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints")
    args = parser.parse_args()
    config = load_config(args.config)
    input_path = args.input or config["data"]["predictions_path"]
    train_records = load_jsonl(input_path, split=config["experiment"]["train_split"])
    test_records = load_jsonl(input_path, split=config["experiment"]["evaluation_split"])
    reward_values = config["reward"]["lambda_large_values"]
    rows = []

    for offset, lambda_large in enumerate(reward_values):
        reward_config = RewardConfig(
            correctness_reward=float(config["reward"]["correctness_reward"]),
            lambda_large=float(lambda_large),
            lambda_latency=float(config["reward"]["lambda_latency"]),
            latency_reference_ms=float(config["reward"]["latency_reference_ms"]),
        )
        algorithm = config["bandit"].get("algorithm", "fitted_q")
        if algorithm == "fitted_q":
            router = FittedQBanditRouter(
                reward_config=reward_config,
                l2=float(config["bandit"].get("l2", 0.01)),
            )
            router.fit(train_records)
        elif algorithm == "policy_gradient":
            router = PolicyGradientBanditRouter(
                probability_threshold=float(config["bandit"]["probability_threshold"]),
                reward_config=reward_config,
            )
            router.fit(
                train_records,
                epochs=int(config["bandit"]["epochs"]),
                learning_rate=float(config["bandit"]["learning_rate"]),
                baseline_momentum=float(config["bandit"]["baseline_momentum"]),
                seed=int(config["experiment"]["seed"]) + offset,
            )
        else:
            raise ValueError("Unknown bandit algorithm: {}".format(algorithm))
        checkpoint = Path(args.checkpoint_dir) / "{}_lambda_{:.3f}.json".format(algorithm, lambda_large)
        router.save(str(checkpoint))
        row = evaluate_router(
            test_records,
            router,
            small_model_cost=float(config["cost"]["small_model_units"]),
            large_model_cost=float(config["cost"]["large_model_units"]),
        ).to_dict()
        row["checkpoint"] = str(checkpoint)
        row["final_training_reward"] = router.training_history[-1]
        rows.append(row)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Trained {} bandit routers; wrote {}".format(len(rows), output_path))


if __name__ == "__main__":
    main()
