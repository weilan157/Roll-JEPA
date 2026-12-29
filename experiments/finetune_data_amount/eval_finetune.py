"""Evaluate a fine-tuned checkpoint on one LIBERO suite.

Thin wrapper around eval_parallel_roll_jepa.main() so that the finetuned
config/checkpoint can be evaluated without editing anything in the main repo.
"""

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task_suite", required=True)
    parser.add_argument("--num_trials", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_tasks", type=int, default=0)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--output_dir", type=Path, default=None)
    args = parser.parse_args()

    config = args.run_dir / "config_finetune.yaml"
    if not config.is_file():
        raise FileNotFoundError(config)
    output_dir = args.output_dir or (
        PROJECT_ROOT / "experiments/finetune_data_amount/eval" / args.run_dir.name
        / args.task_suite / args.checkpoint.stem
    )
    cmd = [
        sys.executable, "-u", str(PROJECT_ROOT / "eval_parallel_roll_jepa.py"),
        "--config", str(config),
        "--checkpoint", str(args.checkpoint),
        "--task_suite", args.task_suite,
        "--num_workers", str(args.num_workers),
        "--num_trials", str(args.num_trials),
        "--seed", str(args.seed),
        "--no_video",
        "--output_dir", str(output_dir),
    ]
    if args.max_tasks:
        cmd += ["--max_tasks", str(args.max_tasks)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
