"""Run the two-stage adapter-first -> action-calibration ablation.

Stage 1 is the existing ``adapter_high_frozen`` checkpoint (interface + visual
adapter, full action MLP frozen, 10 epochs).  Stage 2 freezes the interface and
adapter and lightly calibrates either the full action MLP or a fresh stable
residual for a few epochs.  This tests whether the action module can recover
relative-placement performance without giving up the long-horizon gain.
"""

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
    COMPLEX_TASKS,
    RUNS_ROOT,
)

PY_MAIN = PROJECT_ROOT / ".venv/bin/python"

STAGE1_VARIANT = "adapter_high_frozen"
VARIANTS = {
    "two_stage_full_2ep": {"epochs": 2, "residual": False, "action_lr": 2e-5},
    "two_stage_full_3ep": {"epochs": 3, "residual": False, "action_lr": 2e-5},
    "two_stage_full_5ep": {"epochs": 5, "residual": False, "action_lr": 2e-5},
    "two_stage_res_5ep": {"epochs": 5, "residual": True, "action_lr": 2e-5},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--tasks", nargs="+", choices=list(COMPLEX_TASKS), default=list(COMPLEX_TASKS))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    log_dir = RUNS_ROOT / "adapter_centric" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stage1_tpl = str(
        CHECKPOINT_ROOT / "adapter_centric" / f"{STAGE1_VARIANT}_k3" / "{short}" / "fusion_ac.pt"
    )
    for variant in args.variants:
        spec = VARIANTS[variant]
        t0 = time.time()
        for short in args.tasks:
            stage1 = Path(stage1_tpl.format(short=short))
            if not stage1.exists():
                raise SystemExit(f"missing stage-1 checkpoint: {stage1}")
            out = CHECKPOINT_ROOT / "adapter_centric" / f"{variant}_k3" / short / "fusion_ac.pt"
            if out.exists() and not args.force:
                print(f"[{variant}] reuse {out}", flush=True)
                continue
            if out.exists():
                out.unlink()
            log = log_dir / f"{variant}_k3_{short}_train.log"
            cmd = [
                str(PY_MAIN), "experiments/qwen35_fusion/arch/train_action_stage2.py",
                "--init-checkpoint", str(stage1),
                "--output", str(out),
                "--epochs", str(spec["epochs"]),
                "--batch-size", "8",
                "--num-workers", "2",
                "--action-lr", str(spec["action_lr"]),
                "--seed", str(args.seed),
                "--device", "cuda",
            ]
            if spec["residual"]:
                cmd += ["--residual"]
            print(f"[{variant}] stage-2 {short}", flush=True)
            with open(log, "w") as handle:
                result = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise RuntimeError(f"stage-2 failed for {variant} {short}; see {log}")
        if args.skip_eval:
            continue
        name = f"ac_{variant}_k3"
        tpl = str(
            CHECKPOINT_ROOT / "adapter_centric" / f"{variant}_k3" / "{short}" / "fusion_ac.pt"
        )
        eval_cmd = [
            str(PY_MAIN), "experiments/qwen35_fusion/arch/run_arch_eval.py",
            "--checkpoint-template", tpl,
            "--name", name,
            "--tasks", *args.tasks,
            "--trials", str(args.trials),
            "--max-steps", str(args.max_steps),
            "--seed", str(args.seed),
        ]
        print(f"[{variant}] eval {name}", flush=True)
        subprocess.run(eval_cmd, cwd=PROJECT_ROOT, check=True)
        print(f"[{variant}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
