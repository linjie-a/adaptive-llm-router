"""Select confidence thresholds on dev reward, then report untouched test metrics."""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.config import load_config
from adaptive_router.data import load_jsonl
from adaptive_router.metrics import evaluate_router
from adaptive_router.reward import RewardConfig, average_router_reward
from adaptive_router.routers import ThresholdRouter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input")
    parser.add_argument("--dev-split", default="dev")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--output", default="outputs/tables/selected_threshold_metrics.csv")
    args = parser.parse_args()
    config = load_config(args.config)
    input_path = args.input or config["data"]["predictions_path"]
    dev_records = load_jsonl(input_path, split=args.dev_split)
    test_records = load_jsonl(input_path, split=args.test_split)
    metric_name = config["routing"]["threshold_metric"]
    rows = []

    for lambda_large in config["reward"]["lambda_large_values"]:
        reward_config = RewardConfig(
            correctness_reward=float(config["reward"]["correctness_reward"]),
            lambda_large=float(lambda_large),
            lambda_latency=float(config["reward"]["lambda_latency"]),
            latency_reference_ms=float(config["reward"]["latency_reference_ms"]),
        )
        candidates = []
        for threshold in config["routing"]["threshold_values"]:
            router = ThresholdRouter(float(threshold), metric=metric_name)
            candidates.append((average_router_reward(dev_records, router, reward_config), router))
        candidates.sort(
            key=lambda item: (item[0], -evaluate_router(dev_records, item[1]).escalation_rate),
            reverse=True,
        )
        dev_reward, selected_router = candidates[0]
        row = evaluate_router(
            test_records,
            selected_router,
            small_model_cost=float(config["cost"]["small_model_units"]),
            large_model_cost=float(config["cost"]["large_model_units"]),
        ).to_dict()
        row["lambda_large"] = float(lambda_large)
        row["dev_reward"] = dev_reward
        row["test_reward"] = average_router_reward(test_records, selected_router, reward_config)
        rows.append(row)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Selected {} thresholds on dev; wrote {}".format(len(rows), output_path))


if __name__ == "__main__":
    main()
