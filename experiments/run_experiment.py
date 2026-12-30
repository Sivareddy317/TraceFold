"""Run any frozen IEEE benchmark/ablation script against ../data without modifying frozen files.

Usage:
    python experiments/run_experiment.py dev_eval.py
    python experiments/run_experiment.py final_test_eval.py
    python experiments/run_experiment.py ablation_eval.py --final
    python experiments/run_experiment.py cross_generator_eval.py --other llm_launder_dataset_qwen.jsonl
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python experiments/run_experiment.py <script_name.py> [args...]")
        sys.exit(1)

    repo_root = Path(__file__).resolve().parent.parent
    exp_dir = repo_root / "experiments"
    data_dir = repo_root / "data"

    script_name = sys.argv[1]
    script_path = exp_dir / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Experiment script not found: {script_path}")

    sys.path.insert(0, str(exp_dir))
    os.chdir(data_dir)
    sys.argv = [str(script_path)] + sys.argv[2:]
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
