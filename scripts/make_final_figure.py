"""Create the final threshold vs fitted-Q vs PPO accuracy-cost figure."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.plotting import plot_final_accuracy_cost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", required=True)
    parser.add_argument("--fitted", required=True)
    parser.add_argument("--ppo", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plot_final_accuracy_cost(args.baselines, args.fitted, args.ppo, args.output)
    print("Wrote {}".format(args.output))


if __name__ == "__main__":
    main()

