"""Validate, summarize, and plot matched Transformers/vLLM benchmark results."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--transformers", required=True)
    parser.add_argument("--vllm", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-figure", required=True)
    args = parser.parse_args()

    transformers_result = json.loads(Path(args.transformers).read_text(encoding="utf-8"))
    vllm_result = json.loads(Path(args.vllm).read_text(encoding="utf-8"))
    matched_fields = [
        "served_model",
        "split",
        "request_count",
        "repeats",
        "max_model_len",
        "output_tokens_per_request",
    ]
    for field in matched_fields:
        if transformers_result[field] != vllm_result[field]:
            raise ValueError("Benchmark field '{}' does not match".format(field))
    if transformers_result["workload"]["sha256"] != vllm_result["workload"]["sha256"]:
        raise ValueError("Prompt workload hashes do not match")

    transformers_by_level = {
        row["parallelism"]: row["summary"] for row in transformers_result["configurations"]
    }
    vllm_by_level = {row["parallelism"]: row["summary"] for row in vllm_result["configurations"]}
    levels = sorted(set(transformers_by_level).intersection(vllm_by_level))
    if 1 not in transformers_by_level:
        raise ValueError("Transformers batch size 1 is required as the sequential baseline")
    sequential_rps = transformers_by_level[1]["requests_per_second_mean"]
    rows = []
    for level in levels:
        tf = transformers_by_level[level]
        vl = vllm_by_level[level]
        rows.append(
            {
                "parallelism": level,
                "transformers_requests_per_second": tf["requests_per_second_mean"],
                "vllm_requests_per_second": vl["requests_per_second_mean"],
                "same_parallelism_throughput_speedup": vl["requests_per_second_mean"]
                / tf["requests_per_second_mean"],
                "vllm_vs_transformers_batch1_speedup": vl["requests_per_second_mean"]
                / sequential_rps,
                "transformers_token_per_second": tf["completion_tokens_per_second_mean"],
                "vllm_token_per_second": vl["completion_tokens_per_second_mean"],
                "transformers_latency_mean_ms": tf["latency_mean_seconds"] * 1000,
                "vllm_latency_mean_ms": vl["latency_mean_seconds"] * 1000,
                "transformers_latency_p95_ms": tf["latency_p95_seconds"] * 1000,
                "vllm_latency_p95_ms": vl["latency_p95_seconds"] * 1000,
            }
        )

    best_service = max(rows, key=lambda row: row["vllm_vs_transformers_batch1_speedup"])
    best_matched = max(rows, key=lambda row: row["same_parallelism_throughput_speedup"])
    max_parallelism = max(rows, key=lambda row: row["parallelism"])
    single_request = next(row for row in rows if row["parallelism"] == 1)
    summary = {
        "comparison_scope": (
            "Same Qwen2.5-0.5B snapshot, prompts, FP16, {} generated tokens, "
            "{} requests, {} repeats. Transformers uses static batching; vLLM uses "
            "closed-loop concurrent API requests with continuous batching."
        ).format(
            transformers_result["output_tokens_per_request"],
            transformers_result["request_count"],
            transformers_result["repeats"],
        ),
        "workload_sha256": transformers_result["workload"]["sha256"],
        "transformers_environment": transformers_result["environment"],
        "vllm_environment": vllm_result["environment"],
        "rows": rows,
        "headline": {
            "single_request_throughput_speedup": single_request[
                "same_parallelism_throughput_speedup"
            ],
            "single_request_p95_latency_reduction": 1.0
            - single_request["vllm_latency_p95_ms"]
            / single_request["transformers_latency_p95_ms"],
            "max_parallelism": max_parallelism["parallelism"],
            "max_parallelism_same_level_speedup": max_parallelism[
                "same_parallelism_throughput_speedup"
            ],
            "max_parallelism_vs_transformers_batch1_speedup": max_parallelism[
                "vllm_vs_transformers_batch1_speedup"
            ],
            "max_parallelism_p95_latency_reduction": 1.0
            - max_parallelism["vllm_latency_p95_ms"]
            / max_parallelism["transformers_latency_p95_ms"],
            "best_vllm_parallelism": best_service["parallelism"],
            "vllm_vs_transformers_batch1_speedup": best_service[
                "vllm_vs_transformers_batch1_speedup"
            ],
            "best_same_parallelism_level": best_matched["parallelism"],
            "best_same_parallelism_throughput_speedup": best_matched[
                "same_parallelism_throughput_speedup"
            ],
        },
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib.pyplot as plt

    x = [row["parallelism"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(
        x,
        [row["transformers_requests_per_second"] for row in rows],
        marker="o",
        label="Transformers static batch",
    )
    axes[0].plot(
        x,
        [row["vllm_requests_per_second"] for row in rows],
        marker="o",
        label="vLLM continuous batch",
    )
    axes[0].set_xlabel("Batch size / concurrency")
    axes[0].set_ylabel("Requests per second")
    axes[0].set_title("Matched generation throughput")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        x,
        [row["same_parallelism_throughput_speedup"] for row in rows],
        marker="o",
        label="vLLM / same-size TF batch",
    )
    axes[1].plot(
        x,
        [row["vllm_vs_transformers_batch1_speedup"] for row in rows],
        marker="o",
        label="vLLM / TF batch=1",
    )
    axes[1].axhline(1.0, color="black", linewidth=1, linestyle="--")
    axes[1].set_xlabel("vLLM concurrency")
    axes[1].set_ylabel("Throughput ratio")
    axes[1].set_title("Measured throughput speedup")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    output_figure = Path(args.output_figure)
    output_figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_figure, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(json.dumps(summary["headline"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
