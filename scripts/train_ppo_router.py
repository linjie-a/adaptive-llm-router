"""Train PPO routing policies over cached records with multiple random seeds."""

import argparse
import csv
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.config import load_config
from adaptive_router.data import load_jsonl
from adaptive_router.metrics import evaluate_router
from adaptive_router.ppo_router import StableBaselinesPpoRouter
from adaptive_router.reward import RewardConfig
from adaptive_router.rl_env import CachedRoutingEnv


def _write_csv(rows, path):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/arc_qwen_1000.yaml")
    parser.add_argument("--input")
    parser.add_argument("--output", default="outputs/tables/ppo_seed_metrics.csv")
    parser.add_argument("--summary-output", default="outputs/tables/ppo_summary_metrics.csv")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints/ppo")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    config = load_config(args.config)
    input_path = args.input or config["data"]["predictions_path"]
    train_records = load_jsonl(input_path, split=config["experiment"]["train_split"])
    test_records = load_jsonl(input_path, split=config["experiment"]["evaluation_split"])
    ppo_config = config.get("ppo", {})
    seeds = [int(value) for value in ppo_config.get("seeds", [42, 43, 44])]
    raw_rows = []

    for lambda_large in config["reward"]["lambda_large_values"]:
        reward_config = RewardConfig(
            correctness_reward=float(config["reward"]["correctness_reward"]),
            lambda_large=float(lambda_large),
            lambda_latency=float(config["reward"]["lambda_latency"]),
            latency_reference_ms=float(config["reward"]["latency_reference_ms"]),
        )
        for seed in seeds:
            def make_env(current_seed=seed, current_reward=reward_config):
                return CachedRoutingEnv(
                    train_records,
                    reward_config=current_reward,
                    shuffle=True,
                    seed=current_seed,
                )

            env = DummyVecEnv([make_env])
            model = PPO(
                "MlpPolicy",
                env,
                learning_rate=float(ppo_config.get("learning_rate", 3e-4)),
                n_steps=int(ppo_config.get("n_steps", 256)),
                batch_size=int(ppo_config.get("batch_size", 64)),
                gamma=float(ppo_config.get("gamma", 0.0)),
                gae_lambda=1.0,
                policy_kwargs={"net_arch": [32, 32]},
                seed=seed,
                verbose=0,
                device=args.device,
            )
            model.learn(total_timesteps=int(ppo_config.get("total_timesteps", 30000)))
            checkpoint = Path(args.checkpoint_dir) / "ppo_lambda_{:.3f}_seed_{}".format(lambda_large, seed)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            model.save(str(checkpoint))
            router = StableBaselinesPpoRouter(
                model,
                lambda_large=float(lambda_large),
                lambda_latency=reward_config.lambda_latency,
                seed=seed,
            )
            row = evaluate_router(
                test_records,
                router,
                small_model_cost=float(config["cost"]["small_model_units"]),
                large_model_cost=float(config["cost"]["large_model_units"]),
            ).to_dict()
            row["checkpoint"] = str(checkpoint)
            raw_rows.append(row)
            env.close()
            print(
                "PPO lambda_large={:.3f} seed={} accuracy={:.4f} escalation={:.4f}".format(
                    lambda_large, seed, row["accuracy"], row["escalation_rate"]
                ),
                flush=True,
            )

    _write_csv(raw_rows, args.output)
    summary_rows = []
    for lambda_large in config["reward"]["lambda_large_values"]:
        selected = [row for row in raw_rows if float(row["lambda_large"]) == float(lambda_large)]
        summary = {"router": "rl_ppo", "lambda_large": float(lambda_large), "seed_count": len(selected)}
        for metric in ["accuracy", "escalation_rate", "average_latency_ms", "normalized_compute_cost"]:
            values = [float(row[metric]) for row in selected]
            summary[metric] = statistics.mean(values)
            summary[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        summary_rows.append(summary)
    _write_csv(summary_rows, args.summary_output)
    print("Wrote {} and {}".format(args.output, args.summary_output))


if __name__ == "__main__":
    main()
