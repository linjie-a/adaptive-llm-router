"""Bootstrap confidence intervals for final deterministic routing strategies."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.bandit import load_bandit_router
from adaptive_router.config import load_config
from adaptive_router.data import load_jsonl
from adaptive_router.ppo_router import StableBaselinesPpoRouter
from adaptive_router.routers import AlwaysLargeRouter, AlwaysSmallRouter, ThresholdRouter


def _per_record_metrics(records, router, small_cost, large_cost):
    correct = []
    escalation = []
    latency = []
    cost = []
    for record in records:
        action = int(router.route(record))
        escalation.append(action)
        if action == 0:
            correct.append(float(record.small_correct))
            latency.append(record.small_latency_ms)
            cost.append(small_cost / large_cost)
        else:
            correct.append(float(record.large_correct))
            if router.requires_small_probe:
                latency.append(record.small_latency_ms + record.large_latency_ms)
                cost.append((small_cost + large_cost) / large_cost)
            else:
                latency.append(record.large_latency_ms)
                cost.append(1.0)
    return {
        "accuracy": np.asarray(correct, dtype=np.float64),
        "escalation_rate": np.asarray(escalation, dtype=np.float64),
        "average_latency_ms": np.asarray(latency, dtype=np.float64),
        "normalized_compute_cost": np.asarray(cost, dtype=np.float64),
    }


def _summarize(name, arrays, rng, iterations):
    count = len(arrays["accuracy"])
    indices = rng.integers(0, count, size=(iterations, count))
    row = {"strategy": name, "sample_count": count, "bootstrap_iterations": iterations}
    for metric, values in arrays.items():
        bootstrap_values = values[indices].mean(axis=1)
        row[metric] = float(values.mean())
        row[metric + "_ci_low"] = float(np.quantile(bootstrap_values, 0.025))
        row[metric + "_ci_high"] = float(np.quantile(bootstrap_values, 0.975))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/arc_qwen_1000.yaml")
    parser.add_argument("--input")
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--fitted-checkpoint", required=True)
    parser.add_argument("--ppo-checkpoint", required=True)
    parser.add_argument("--ppo-lambda-large", type=float, default=0.15)
    parser.add_argument("--ppo-seed", type=int, default=44)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="outputs/tables/bootstrap_metrics.csv")
    args = parser.parse_args()

    config = load_config(args.config)
    input_path = args.input or config["data"]["predictions_path"]
    records = load_jsonl(input_path, split=config["experiment"]["evaluation_split"])
    routers = [
        ("always_small", AlwaysSmallRouter()),
        ("always_large", AlwaysLargeRouter()),
        ("threshold_{:.2f}".format(args.threshold), ThresholdRouter(args.threshold)),
        ("fitted_q_lambda_0.15", load_bandit_router(args.fitted_checkpoint)),
        (
            "ppo_lambda_{:.2f}_seed_{}".format(args.ppo_lambda_large, args.ppo_seed),
            StableBaselinesPpoRouter.load(
                args.ppo_checkpoint,
                lambda_large=args.ppo_lambda_large,
                lambda_latency=float(config["reward"]["lambda_latency"]),
                seed=args.ppo_seed,
                device="cpu",
            ),
        ),
    ]
    rng = np.random.default_rng(args.seed)
    rows = []
    for name, router in routers:
        arrays = _per_record_metrics(
            records,
            router,
            float(config["cost"]["small_model_units"]),
            float(config["cost"]["large_model_units"]),
        )
        rows.append(_summarize(name, arrays, rng, args.iterations))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Wrote bootstrap intervals for {} strategies to {}".format(len(rows), output_path))


if __name__ == "__main__":
    main()

