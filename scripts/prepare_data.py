"""Generate a deterministic mock prediction cache for pipeline verification."""

import argparse
import math
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.data import PredictionRecord, save_jsonl


LABELS = ["A", "B", "C", "D"]


def _wrong_label(rng, gold):
    return rng.choice([label for label in LABELS if label != gold])


def _clamp(value, low, high):
    return max(low, min(high, value))


def generate_records(count, seed):
    rng = random.Random(seed)
    records = []
    train_end = int(count * 0.65)
    dev_end = int(count * 0.82)
    for index in range(count):
        difficulty = rng.betavariate(2.0, 2.0)
        gold = rng.choice(LABELS)
        small_accuracy = _clamp(0.96 - 0.72 * difficulty, 0.26, 0.96)
        large_accuracy = _clamp(0.995 - 0.22 * difficulty, 0.72, 0.995)
        small_correct = rng.random() < small_accuracy
        large_correct = rng.random() < large_accuracy
        small_prediction = gold if small_correct else _wrong_label(rng, gold)
        large_prediction = gold if large_correct else _wrong_label(rng, gold)
        confidence = _clamp(
            0.95 - 0.68 * difficulty + rng.gauss(0.0, 0.06) - (0.13 if not small_correct else 0.0),
            0.05,
            0.99,
        )
        remaining = max((1.0 - confidence) / 3.0, 1e-8)
        entropy = -confidence * math.log(confidence) - 3.0 * remaining * math.log(remaining)
        question_length = int(20 + 360 * difficulty + rng.randint(0, 45))
        small_tokens = max(1, int(4 + 18 * difficulty + rng.gauss(0.0, 2.0)))
        large_tokens = max(1, int(7 + 28 * difficulty + rng.gauss(0.0, 3.0)))
        small_latency = max(1.0, 24.0 + 0.42 * question_length + 2.1 * small_tokens + rng.gauss(0.0, 5.0))
        large_latency = max(1.0, 82.0 + 0.95 * question_length + 4.8 * large_tokens + rng.gauss(0.0, 12.0))
        split = "train" if index < train_end else ("dev" if index < dev_end else "test")
        records.append(
            PredictionRecord(
                sample_id="demo-{:05d}".format(index),
                split=split,
                gold_label=gold,
                small_prediction=small_prediction,
                large_prediction=large_prediction,
                small_confidence=round(confidence, 6),
                small_entropy=round(entropy, 6),
                question_length=question_length,
                small_output_tokens=small_tokens,
                large_output_tokens=large_tokens,
                small_latency_ms=round(small_latency, 3),
                large_latency_ms=round(large_latency, 3),
            )
        )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/predictions/demo_predictions.jsonl")
    parser.add_argument("--count", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 10:
        raise ValueError("--count must be at least 10")
    records = generate_records(args.count, args.seed)
    save_jsonl(records, args.output)
    print("Wrote {} records to {}".format(len(records), args.output))


if __name__ == "__main__":
    main()

