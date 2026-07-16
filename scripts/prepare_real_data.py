"""Download and normalize a deterministic ARC-Challenge subset."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.task_data import MultipleChoiceSample, save_task_jsonl


def _normalize_item(item, split, index):
    original_labels = [str(value) for value in item["choices"]["label"]]
    texts = [str(value) for value in item["choices"]["text"]]
    answer_key = str(item["answerKey"])
    if answer_key not in original_labels:
        raise ValueError("Answer key '{}' is absent from choice labels {}".format(answer_key, original_labels))
    answer_index = original_labels.index(answer_key)
    normalized_labels = [chr(ord("A") + position) for position in range(len(texts))]
    choices = {label: text for label, text in zip(normalized_labels, texts)}
    return MultipleChoiceSample(
        sample_id="arc-{}-{:05d}".format(split, index),
        split=split,
        question=str(item["question"]),
        choices=choices,
        gold_label=normalized_labels[answer_index],
        source="allenai/ai2_arc:ARC-Challenge",
        category="science_reasoning",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/processed/arc_challenge_500.jsonl")
    parser.add_argument("--train-count", type=int, default=300)
    parser.add_argument("--dev-count", type=int, default=100)
    parser.add_argument("--test-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    from datasets import load_dataset

    dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge")
    requests = [("train", "train", args.train_count), ("validation", "dev", args.dev_count), ("test", "test", args.test_count)]
    samples = []
    for source_split, target_split, count in requests:
        available = dataset[source_split].shuffle(seed=args.seed)
        selected = available.select(range(min(count, len(available))))
        samples.extend(_normalize_item(item, target_split, index) for index, item in enumerate(selected))
    save_task_jsonl(samples, args.output)
    print("Wrote {} ARC-Challenge samples to {}".format(len(samples), args.output))


if __name__ == "__main__":
    main()

