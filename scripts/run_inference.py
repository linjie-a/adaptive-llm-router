"""Run small and large Hugging Face models sequentially and build routing cache."""

import argparse
import gc
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.data import PredictionRecord, save_jsonl
from adaptive_router.hf_inference import HuggingFaceMultipleChoiceScorer
from adaptive_router.task_data import load_task_jsonl


def _load_model_cache(path, model_name, sample_ids):
    cache_path = Path(path)
    if not cache_path.exists():
        return None
    rows = []
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if (
        len(rows) == len(sample_ids)
        and {row["sample_id"] for row in rows} == set(sample_ids)
        and all(row.get("model_name") == model_name for row in rows)
    ):
        print("Reusing complete cache {}".format(cache_path))
        return rows
    return None


def _run_model(samples, model_name, cache_path, device, batch_size, max_length, force):
    sample_ids = [sample.sample_id for sample in samples]
    if not force:
        existing = _load_model_cache(cache_path, model_name, sample_ids)
        if existing is not None:
            return existing
    scorer = HuggingFaceMultipleChoiceScorer(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )
    destination = Path(cache_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    rows = []
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for index, result in enumerate(scorer.iter_score(samples), start=1):
            rows.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 25 == 0 or index == len(samples):
                print("{}: {}/{} samples".format(model_name, index, len(samples)), flush=True)
    temporary.replace(destination)
    del scorer
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/arc_challenge_500.jsonl")
    parser.add_argument("--output", default="data/predictions/arc_qwen_predictions.jsonl")
    parser.add_argument("--cache-dir", default="data/predictions/model_caches")
    parser.add_argument("--small-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--large-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    samples = load_task_jsonl(args.input)
    if args.limit is not None:
        samples = samples[: args.limit]
    cache_dir = Path(args.cache_dir)
    small_rows = _run_model(
        samples,
        args.small_model,
        cache_dir / "small.jsonl",
        args.device,
        args.batch_size,
        args.max_length,
        args.force,
    )
    large_rows = _run_model(
        samples,
        args.large_model,
        cache_dir / "large.jsonl",
        args.device,
        args.batch_size,
        args.max_length,
        args.force,
    )
    small_by_id = {row["sample_id"]: row for row in small_rows}
    large_by_id = {row["sample_id"]: row for row in large_rows}
    records = []
    for sample in samples:
        small = small_by_id[sample.sample_id]
        large = large_by_id[sample.sample_id]
        records.append(
            PredictionRecord(
                sample_id=sample.sample_id,
                split=sample.split,
                gold_label=sample.gold_label,
                small_prediction=str(small["prediction"]),
                large_prediction=str(large["prediction"]),
                small_confidence=float(small["confidence"]),
                small_entropy=float(small["entropy"]),
                question_length=int(small["question_tokens"]),
                small_output_tokens=int(small["output_tokens"]),
                large_output_tokens=int(large["output_tokens"]),
                small_latency_ms=float(small["latency_ms"]),
                large_latency_ms=float(large["latency_ms"]),
                task_type="multiple_choice",
                num_choices=len(sample.choices),
            )
        )
    save_jsonl(records, args.output)
    print("Wrote merged routing cache with {} samples to {}".format(len(records), args.output))


if __name__ == "__main__":
    main()

