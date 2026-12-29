"""Evaluate a small-suite fine-tuned checkpoint on ALL 4 suites (task transfer).

Reuses ``eval_parallel_roll_jepa.main()`` by generating a config whose
``dataset.dataset_dirs`` points at the FULL 4-suite converted dataset (so tasks
in all suites get their proper global task_id from the 40-row embedding).
"""
import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
FULL_ROOT = Path("/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--suites", nargs="+", default=list(SUITES))
    ap.add_argument("--num_trials", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=8)
    args = ap.parse_args()

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.run_dir / "config_finetune.yaml")
    cfg.dataset.task_suites = list(SUITES)
    for s in SUITES:
        cfg.dataset.dataset_dirs[s] = str(FULL_ROOT / f"{s}_hdf5_224")
    cfg.dataset.norm_stats_path = str(FULL_ROOT / "libero_all_stats_proprio7.json")
    cfg_path = args.run_dir / "config_eval_all.yaml"
    OmegaConf.save(cfg, cfg_path)

    for suite in args.suites:
        out = (PROJECT_ROOT / "experiments/task_transfer_small/eval"
               / args.run_dir.name / suite)
        cmd = [sys.executable, "-u", str(PROJECT_ROOT / "eval_parallel_roll_jepa.py"),
               "--config", str(cfg_path), "--checkpoint", str(args.checkpoint),
               "--task_suite", suite, "--num_workers", str(args.num_workers),
               "--num_trials", str(args.num_trials), "--seed", str(args.seed),
               "--no_video", "--output_dir", str(out)]
        print("RUN", suite, flush=True)
        subprocess.run(cmd, check=True)
        print("DONE", suite, flush=True)


if __name__ == "__main__":
    main()
