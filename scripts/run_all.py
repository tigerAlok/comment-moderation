"""Run the whole project end-to-end (mock LLM, no cost).

Order: EDA -> rules eval -> train ML -> LLM layer -> 3-system comparison.

Usage:
  python scripts/run_all.py                 # full run
  python scripts/run_all.py --skip-eda      # skip EDA (slower)
  python scripts/run_all.py --skip-train    # reuse existing model
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import TRAIN_CSV  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-eda", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    return p.parse_args()


def run_step(label: str, script: str) -> None:
    print("\n" + "=" * 72)
    print(f">>> {label}: {script}")
    print("=" * 72, flush=True)
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"Step failed ({label}) -> {script}")


def main() -> None:
    args = parse_args()
    if not TRAIN_CSV.exists():
        raise SystemExit(
            f"Missing {TRAIN_CSV}. Download the dataset first (see DATA_SETUP.md)."
        )

    if not args.skip_eda:
        run_step("EDA", "scripts/run_eda.py")
    run_step("Rule evaluation", "scripts/run_rules.py")
    if not args.skip_train:
        run_step("Train Layer 2 (ML)", "scripts/train_ml.py")
    run_step("LLM layer + human queue (mock)", "scripts/run_llm_layer.py")
    run_step("3-system comparison", "scripts/compare_systems.py")

    print("\nAll done. See outputs/ for metrics, tables and the review queue.")


if __name__ == "__main__":
    main()
