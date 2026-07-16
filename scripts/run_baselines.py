"""Evaluate always-small, always-large, and threshold routing baselines."""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.config import load_config
from adaptive_router.data import load_jsonl
from adaptive_router.metrics import evaluate_router
from adaptive_router.routers import AlwaysLargeRouter, AlwaysSmallRouter, ThresholdRouter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input")
    parser.add_argument("--split")
    parser.add_argument("--output", default="outputs/tables/baseline_metrics.csv")
    args = parser.parse_args()
    config = load_config(args.config)
    input_path = args.input or config["data"]["predictions_path"]
    split = args.split or config["experiment"]["evaluation_split"]
    records = load_jsonl(input_path, split=split)

    routers = [AlwaysSmallRouter(), AlwaysLargeRouter()]
    metric = config["routing"]["threshold_metric"]
    routers.extend(ThresholdRouter(value, metric=metric) for value in config["routing"]["threshold_values"])
    rows = [
        evaluate_router(
            records,
            router,
            small_model_cost=float(config["cost"]["small_model_units"]),
            large_model_cost=float(config["cost"]["large_model_units"]),
        ).to_dict()
        for router in routers
    ]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print("Evaluated {} routers on {} {} samples".format(len(rows), len(records), split))
    print("Wrote {}".format(output_path))


if __name__ == "__main__":
    main()
