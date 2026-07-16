"""Evaluate a saved contextual-bandit checkpoint on a named split."""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from adaptive_router.bandit import load_bandit_router
from adaptive_router.data import load_jsonl
from adaptive_router.metrics import evaluate_router


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    router = load_bandit_router(args.checkpoint)
    records = load_jsonl(args.input, split=args.split)
    print(json.dumps(evaluate_router(records, router).to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
