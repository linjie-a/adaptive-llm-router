"""Plot the primary accuracy-escalation trade-off figure."""

import csv
from pathlib import Path
from typing import Dict, List


def _read_rows(path: str) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _plot_tradeoff(
    baseline_csv: str,
    rl_csv: str,
    output_path: str,
    x_field: str,
    x_label: str,
) -> None:
    import matplotlib.pyplot as plt

    baseline_rows = _read_rows(baseline_csv)
    rl_rows = _read_rows(rl_csv)
    threshold_rows = [row for row in baseline_rows if row["router"] == "threshold"]
    direct_rows = [row for row in baseline_rows if row["router"] != "threshold"]

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    if threshold_rows:
        threshold_rows.sort(key=lambda row: float(row["escalation_rate"]))
        axis.plot(
            [float(row[x_field]) for row in threshold_rows],
            [float(row["accuracy"]) for row in threshold_rows],
            marker="o",
            label="Confidence threshold",
        )
    for row in direct_rows:
        axis.scatter(
            float(row[x_field]),
            float(row["accuracy"]),
            s=70,
            label=row["router"],
        )
    if rl_rows:
        axis.plot(
            [float(row[x_field]) for row in rl_rows],
            [float(row["accuracy"]) for row in rl_rows],
            marker="s",
            linestyle="--",
            label="RL bandit",
        )
    axis.set_xlabel(x_label)
    axis.set_ylabel("Accuracy")
    all_rows = baseline_rows + rl_rows
    x_values = [float(row[x_field]) for row in all_rows]
    margin = max((max(x_values) - min(x_values)) * 0.05, 0.03)
    axis.set_xlim(min(x_values) - margin, max(x_values) + margin)
    axis.set_ylim(0.0, 1.03)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(destination), dpi=180)
    plt.close(figure)


def plot_accuracy_escalation(baseline_csv: str, rl_csv: str, output_path: str) -> None:
    _plot_tradeoff(baseline_csv, rl_csv, output_path, "escalation_rate", "Escalation rate")


def plot_accuracy_cost(baseline_csv: str, rl_csv: str, output_path: str) -> None:
    _plot_tradeoff(
        baseline_csv,
        rl_csv,
        output_path,
        "normalized_compute_cost",
        "Normalized compute cost (always-large = 1.0)",
    )


def plot_final_accuracy_cost(
    baseline_csv: str,
    fitted_csv: str,
    ppo_summary_csv: str,
    output_path: str,
) -> None:
    import matplotlib.pyplot as plt

    baseline_rows = _read_rows(baseline_csv)
    fitted_rows = _read_rows(fitted_csv)
    ppo_rows = _read_rows(ppo_summary_csv)
    thresholds = [row for row in baseline_rows if row["router"] == "threshold"]
    thresholds.sort(key=lambda row: float(row["normalized_compute_cost"]))
    direct = [row for row in baseline_rows if row["router"] != "threshold"]

    figure, axis = plt.subplots(figsize=(7.4, 4.9))
    axis.plot(
        [float(row["normalized_compute_cost"]) for row in thresholds],
        [float(row["accuracy"]) for row in thresholds],
        marker="o",
        label="Confidence threshold",
    )
    for row in direct:
        axis.scatter(
            float(row["normalized_compute_cost"]),
            float(row["accuracy"]),
            s=75,
            label=row["router"],
        )
    axis.plot(
        [float(row["normalized_compute_cost"]) for row in fitted_rows],
        [float(row["accuracy"]) for row in fitted_rows],
        marker="s",
        linestyle="--",
        label="Fitted-Q bandit",
    )
    axis.errorbar(
        [float(row["normalized_compute_cost"]) for row in ppo_rows],
        [float(row["accuracy"]) for row in ppo_rows],
        xerr=[float(row["normalized_compute_cost_std"]) for row in ppo_rows],
        yerr=[float(row["accuracy_std"]) for row in ppo_rows],
        marker="^",
        linestyle=":",
        capsize=3,
        label="PPO (3 seeds)",
    )
    axis.set_xlabel("Normalized compute cost (always-large = 1.0)")
    axis.set_ylabel("Accuracy")
    axis.set_ylim(0.0, 1.03)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(destination), dpi=180)
    plt.close(figure)
