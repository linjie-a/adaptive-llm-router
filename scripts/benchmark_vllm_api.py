"""Benchmark a local vLLM OpenAI-compatible chat-completions endpoint."""

import argparse
import concurrent.futures
import json
import statistics
import time
from pathlib import Path

import requests


DEFAULT_PROMPTS = [
    "Return only A. Question: Which option is the first letter? A. A B. B C. C D. D",
    "Return only B. Question: Select the second option. A. first B. second C. third D. fourth",
    "Return only C. Question: Select the third option. A. one B. two C. three D. four",
    "Return only D. Question: Select the fourth option. A. red B. blue C. green D. black",
]


def _request(base_url, model, prompt, timeout):
    started = time.perf_counter()
    response = requests.post(
        base_url.rstrip("/") + "/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 4,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    latency = time.perf_counter() - started
    return {
        "latency_seconds": latency,
        "completion_tokens": int(payload.get("usage", {}).get("completion_tokens", 0)),
        "text": payload["choices"][0]["message"]["content"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", default="outputs/tables/vllm_api_benchmark.json")
    args = parser.parse_args()
    prompts = [DEFAULT_PROMPTS[index % len(DEFAULT_PROMPTS)] for index in range(args.requests)]

    wall_started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = [
            executor.submit(_request, args.base_url, args.model, prompt, args.timeout)
            for prompt in prompts
        ]
        results = [future.result() for future in futures]
    wall_seconds = time.perf_counter() - wall_started
    latencies = [row["latency_seconds"] for row in results]
    total_tokens = sum(row["completion_tokens"] for row in results)
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "request_count": args.requests,
        "concurrency": args.concurrency,
        "wall_seconds": wall_seconds,
        "requests_per_second": args.requests / wall_seconds,
        "completion_tokens_per_second": total_tokens / wall_seconds if total_tokens else 0.0,
        "latency_mean_seconds": statistics.mean(latencies),
        "latency_p50_seconds": statistics.median(latencies),
        "latency_p95_seconds": sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)],
        "examples": results[:4],
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

