"""Create the main accuracy-escalation trade-off plot."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.plotting import plot_accuracy_cost, plot_accuracy_escalation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", default="outputs/tables/baseline_metrics.csv")
    parser.add_argument("--rl", default="outputs/tables/rl_metrics.csv")
    parser.add_argument("--output", default="outputs/figures/accuracy_escalation.png")
    parser.add_argument("--x-axis", choices=["escalation", "cost"], default="escalation")
    args = parser.parse_args()
    if args.x_axis == "cost":
        plot_accuracy_cost(args.baselines, args.rl, args.output)
    else:
        plot_accuracy_escalation(args.baselines, args.rl, args.output)
    print("Wrote {}".format(args.output))


if __name__ == "__main__":
    main()
