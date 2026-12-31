"""Zero-shot evaluation of adapter-centric 40-task checkpoints on the complex tasks."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    CHECKPOINT_ROOT,
    LABELS_TRAIN,
    RUNS_ROOT,
)

PY_MAIN = PROJECT_ROOT / ".venv/bin/python"
DATA_CONFIG = PROJECT_ROOT / "experiments/qwen35_fusion/runs/zeroshot_an/libero40_3demos.yaml"

VARIANTS = {
    "control_orig": {
        "adapter_mode": "base", "action_mode": "full",
        "adapter_lr": 2e-5, "interface_lr": 1e-4, "action_lr": 2e-5,
        "residual_lr": 2e-5, "lowrank_lr": 1e-4,
    },
    "stable_residual": {
        "adapter_mode": "base", "action_mode": "residual",
        "adapter_lr": 1e-4, "interface_lr": 1e-4, "action_lr": 2e-5,
        "residual_lr": 2e-5, "lowrank_lr": 1e-4,
    },
    "lowrank_high": {
        "adapter_mode": "base", "action_mode": "lowrank",
        "adapter_lr": 1e-4, "interface_lr": 1e-4, "action_lr": 2e-5,
        "residual_lr": 2e-5, "lowrank_lr": 1e-4,
    },
    "lowrank_low": {
        "adapter_mode": "base", "action_mode": "lowrank",
        "adapter_lr": 1e-4, "interface_lr": 1e-4, "action_lr": 2e-5,
        "residual_lr": 2e-5, "lowrank_lr": 2e-5,
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["stable_residual", "lowrank_low"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    log_dir = RUNS_ROOT / "adapter_centric" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        spec = VARIANTS[variant]
        t0 = time.time()
        ckpt = CHECKPOINT_ROOT / "adapter_centric" / f"zeroshot_{variant}" / "fusion_ac.pt"
        log = log_dir / f"zeroshot_{variant}_train.log"
        if not ckpt.exists() or args.force:
            if ckpt.exists():
                ckpt.unlink()
            cmd = [
                str(PY_MAIN), "experiments/qwen35_fusion/arch/train_adapter_centric.py",
                "--base-config", str(DATA_CONFIG),
                "--labels", str(LABELS_TRAIN),
                "--output", str(ckpt),
                "--adapter-mode", spec["adapter_mode"],
                "--action-mode", spec["action_mode"],
                "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size),
                "--num-workers", "2",
                "--adapter-lr", str(spec["adapter_lr"]),
                "--interface-lr", str(spec["interface_lr"]),
                "--action-lr", str(spec["action_lr"]),
                "--residual-lr", str(spec["residual_lr"]),
                "--lowrank-lr", str(spec["lowrank_lr"]),
                "--seed", str(args.seed),
                "--device", "cuda",
            ]
            print(f"[zeroshot {variant}] train 40 tasks", flush=True)
            with open(log, "w") as handle:
                result = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise RuntimeError(f"zero-shot training failed: see {log}")
        else:
            print(f"[zeroshot {variant}] reuse {ckpt}", flush=True)
        if args.skip_eval:
            continue
        eval_cmd = [
            str(PY_MAIN), "experiments/qwen35_fusion/arch/run_arch_eval.py",
            "--checkpoint", str(ckpt),
            "--name", f"ac_zeroshot_{variant}",
            "--trials", str(args.trials),
            "--max-steps", str(args.max_steps),
            "--seed", str(args.seed),
        ]
        print(f"[zeroshot {variant}] eval", flush=True)
        subprocess.run(eval_cmd, cwd=PROJECT_ROOT, check=True)
        print(f"[zeroshot {variant}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
