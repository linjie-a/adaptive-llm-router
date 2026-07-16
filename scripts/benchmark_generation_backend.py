"""Benchmark Transformers or vLLM on one deterministic generation workload."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import requests


def percentile(values, quantile):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def format_prompt(tokenizer, sample):
    choices = "\n".join("{}. {}".format(key, value) for key, value in sample["choices"].items())
    user_text = (
        "Question:\n{}\n\nChoices:\n{}\n\n"
        "Answer the question briefly and give the correct option."
    ).format(sample["question"].strip(), choices)
    messages = [
        {"role": "system", "content": "You solve multiple-choice questions accurately."},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_workload(tokenizer, data_path, split, request_count, max_input_tokens):
    prompts = []
    token_counts = []
    sample_ids = []
    with Path(data_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            if sample.get("split") != split:
                continue
            prompt = format_prompt(tokenizer, sample)
            input_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            if input_tokens > max_input_tokens:
                continue
            prompts.append(prompt)
            token_counts.append(input_tokens)
            sample_ids.append(str(sample["sample_id"]))
            if len(prompts) == request_count:
                break
    if len(prompts) != request_count:
        raise ValueError(
            "Only {} eligible prompts found; {} requested".format(len(prompts), request_count)
        )
    digest_payload = json.dumps(prompts, ensure_ascii=False, separators=(",", ":"))
    return prompts, {
        "sha256": hashlib.sha256(digest_payload.encode("utf-8")).hexdigest(),
        "sample_ids": sample_ids,
        "input_tokens_min": min(token_counts),
        "input_tokens_mean": statistics.mean(token_counts),
        "input_tokens_max": max(token_counts),
    }


def summarize_runs(runs):
    all_latencies = [value for run in runs for value in run["latency_samples_seconds"]]
    return {
        "repeat_count": len(runs),
        "wall_seconds_mean": statistics.mean(run["wall_seconds"] for run in runs),
        "requests_per_second_mean": statistics.mean(run["requests_per_second"] for run in runs),
        "requests_per_second_std": statistics.stdev(
            run["requests_per_second"] for run in runs
        )
        if len(runs) > 1
        else 0.0,
        "completion_tokens_per_second_mean": statistics.mean(
            run["completion_tokens_per_second"] for run in runs
        ),
        "completion_tokens_per_second_std": statistics.stdev(
            run["completion_tokens_per_second"] for run in runs
        )
        if len(runs) > 1
        else 0.0,
        "latency_mean_seconds": statistics.mean(all_latencies),
        "latency_p50_seconds": statistics.median(all_latencies),
        "latency_p95_seconds": percentile(all_latencies, 0.95),
    }


def run_transformers(args, tokenizer, prompts):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Transformers benchmark")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        local_files_only=args.local_files_only,
    ).to("cuda")
    model.eval()
    torch.manual_seed(0)

    def generate(batch_prompts):
        encoded = tokenizer(
            batch_prompts,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to("cuda")
        attention_mask = encoded["attention_mask"].to("cuda")
        with torch.inference_mode():
            sequences = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=False,
                min_new_tokens=args.output_tokens,
                max_new_tokens=args.output_tokens,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        return int((sequences.shape[1] - input_ids.shape[1]) * len(batch_prompts))

    configurations = []
    for batch_size in args.parallelism:
        if args.requests % batch_size != 0:
            raise ValueError("Request count must be divisible by every batch size")
        for start in range(0, min(args.warmup_requests, len(prompts)), batch_size):
            generate(prompts[start : start + batch_size])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        runs = []
        for _ in range(args.repeats):
            latencies = []
            completion_tokens = 0
            torch.cuda.synchronize()
            wall_started = time.perf_counter()
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                torch.cuda.synchronize()
                batch_started = time.perf_counter()
                completion_tokens += generate(batch)
                torch.cuda.synchronize()
                batch_seconds = time.perf_counter() - batch_started
                latencies.extend([batch_seconds] * len(batch))
            wall_seconds = time.perf_counter() - wall_started
            runs.append(
                {
                    "wall_seconds": wall_seconds,
                    "requests_per_second": len(prompts) / wall_seconds,
                    "completion_tokens_per_second": completion_tokens / wall_seconds,
                    "completion_tokens": completion_tokens,
                    "latency_samples_seconds": latencies,
                }
            )
        configurations.append(
            {
                "parallelism": batch_size,
                "mode": "static_batch_size",
                "runs": runs,
                "summary": summarize_runs(runs),
                "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / (1024**3),
            }
        )
    return configurations, {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }


def vllm_request(args, prompt):
    started = time.perf_counter()
    response = requests.post(
        args.base_url.rstrip("/") + "/completions",
        json={
            "model": args.served_model,
            "prompt": prompt,
            "temperature": 0.0,
            "max_tokens": args.output_tokens,
            "min_tokens": args.output_tokens,
            "ignore_eos": True,
        },
        timeout=args.timeout,
    )
    response.raise_for_status()
    payload = response.json()
    return {
        "latency_seconds": time.perf_counter() - started,
        "completion_tokens": int(payload["usage"]["completion_tokens"]),
    }


def run_vllm(args, prompts):
    models = requests.get(args.base_url.rstrip("/") + "/models", timeout=args.timeout)
    models.raise_for_status()
    configurations = []
    for concurrency in args.parallelism:
        warmup_prompts = prompts[: max(concurrency, args.warmup_requests)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            list(executor.map(lambda prompt: vllm_request(args, prompt), warmup_prompts))
        runs = []
        for _ in range(args.repeats):
            wall_started = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                results = list(executor.map(lambda prompt: vllm_request(args, prompt), prompts))
            wall_seconds = time.perf_counter() - wall_started
            completion_tokens = sum(row["completion_tokens"] for row in results)
            runs.append(
                {
                    "wall_seconds": wall_seconds,
                    "requests_per_second": len(prompts) / wall_seconds,
                    "completion_tokens_per_second": completion_tokens / wall_seconds,
                    "completion_tokens": completion_tokens,
                    "latency_samples_seconds": [row["latency_seconds"] for row in results],
                }
            )
        configurations.append(
            {
                "parallelism": concurrency,
                "mode": "closed_loop_concurrency",
                "runs": runs,
                "summary": summarize_runs(runs),
            }
        )
    model_entry = models.json()["data"][0]
    served_root = model_entry.get("root")
    served_revision = Path(served_root).name if served_root else None
    return configurations, {
        "python": "WSL vLLM service",
        "vllm": "0.7.3",
        "torch": "2.5.1+cu124",
        "cuda_runtime": "12.4",
        "gpu": "NVIDIA GeForce RTX 2080",
        "served_revision": served_revision,
    }


def parse_parallelism(value):
    result = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not result or any(item <= 0 for item in result):
        raise argparse.ArgumentTypeError("Parallelism must be comma-separated positive integers")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["transformers", "vllm"], required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--data", default="data/processed/arc_challenge_1000.jsonl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--warmup-requests", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--parallelism", type=parse_parallelism, default=[1, 4, 8, 16])
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require the model and tokenizer to already exist in the Hugging Face cache.",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.output_tokens <= 0 or args.output_tokens >= args.max_model_len:
        raise ValueError("output-tokens must be between 1 and max-model-len - 1")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        use_fast=True,
        local_files_only=args.local_files_only,
    )
    prompts, workload = load_workload(
        tokenizer,
        args.data,
        args.split,
        args.requests,
        args.max_model_len - args.output_tokens,
    )
    if args.backend == "transformers":
        configurations, environment = run_transformers(args, tokenizer, prompts)
    else:
        configurations, environment = run_vllm(args, prompts)
    payload = {
        "backend": args.backend,
        "model_reference": args.served_model,
        "served_model": args.served_model,
        "data": args.data,
        "split": args.split,
        "request_count": args.requests,
        "warmup_requests": args.warmup_requests,
        "repeats": args.repeats,
        "max_model_len": args.max_model_len,
        "output_tokens_per_request": args.output_tokens,
        "workload": workload,
        "environment": environment,
        "configurations": configurations,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    concise = {
        "backend": args.backend,
        "workload_sha256": workload["sha256"],
        "results": [
            {"parallelism": row["parallelism"], **row["summary"]} for row in configurations
        ],
    }
    print(json.dumps(concise, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
