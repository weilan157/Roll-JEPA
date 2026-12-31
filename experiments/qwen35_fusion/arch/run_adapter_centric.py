"""Run the adapter-centric complex-task few-shot ablation.

Each variant trains one policy per unseen task on the same k-shot view, then
launches the unified closed-loop evaluator.  Variants separate three factors:

* adapter LR (2e-5 vs 1e-4)
* action-module treatment (full-head, frozen-head, stable residual)
* visual adapter architecture (base vs conditioned)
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
    LABELS_LIBERO90_V2,
    RUNS_ROOT,
)

PY_MAIN = PROJECT_ROOT / ".venv/bin/python"

VARIANTS = {
    # Reproduction control of the previous strong baseline recipe using the
    # new data/architecture pipeline.
    "control_orig": {
        "adapter_mode": "base",
        "action_mode": "full",
        "adapter_lr": 2e-5,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
    },
    # Raise the visual adapter LR while keeping the full action head at the old LR.
    "adapter_high_full": {
        "adapter_mode": "base",
        "action_mode": "full",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
    },
    # Adapter is the only transfer module; the action head stays frozen.
    "adapter_high_frozen": {
        "adapter_mode": "base",
        "action_mode": "frozen",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
    },
    # Stable action head: frozen base MLP + zero-initialized gated residual.
    "stable_residual": {
        "adapter_mode": "base",
        "action_mode": "residual",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
    },
    # Proposed architecture: conditioned spatial adapter + stable residual.
    "cva_stable": {
        "adapter_mode": "conditioned",
        "action_mode": "residual",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
    },
    # Optional architecture-only control: conditioned adapter + full action head.
    "cva_full": {
        "adapter_mode": "conditioned",
        "action_mode": "full",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
    },
    # Low-rank hidden/output adapter on the frozen action MLP.
    "lowrank_high": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 1e-4,
    },
    "lowrank_low": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
    },
    # CVA component ablations, all with the low-rank action adapter.
    "cva_pe_low": {
        "adapter_mode": "conditioned",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "use_position": True,
        "use_film": False,
        "use_query": False,
    },
    "cva_film_low": {
        "adapter_mode": "conditioned",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "use_position": False,
        "use_film": True,
        "use_query": False,
    },
    "cva_query_low": {
        "adapter_mode": "conditioned",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "use_position": False,
        "use_film": False,
        "use_query": True,
    },
    "cva_all_low": {
        "adapter_mode": "conditioned",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "use_position": True,
        "use_film": True,
        "use_query": True,
    },
    # Low-rank action adapter rank / LR sensitivity.
    "lowrank_r16": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "lowrank_rank": 16,
    },
    "lowrank_r64": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "lowrank_rank": 64,
    },
    "lowrank_lr5e5": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 5e-5,
    },
    "lowrank_lr1e5": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 1e-5,
    },
    # Stable action adapter component ablations and adapter-LR control.
    "lowrank_hidden_only": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "action_use_hidden": True,
        "action_use_output": False,
    },
    "lowrank_output_only": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
        "action_use_hidden": False,
        "action_use_output": True,
    },
    "lowrank_adapter_low": {
        "adapter_mode": "base",
        "action_mode": "lowrank",
        "adapter_lr": 2e-5,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "lowrank_lr": 2e-5,
    },
    # Stable residual with a stronger action-module LR / longer budget.
    "stable_residual_hi": {
        "adapter_mode": "base",
        "action_mode": "residual",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 1e-4,
    },
    "stable_residual_20ep": {
        "adapter_mode": "base",
        "action_mode": "residual",
        "adapter_lr": 1e-4,
        "interface_lr": 1e-4,
        "action_lr": 2e-5,
        "residual_lr": 2e-5,
        "epochs": 20,
    },
}


def build_train_command(
    variant: str, short: str, k: int, epochs: int, seed: int, tag: str
) -> tuple[list[str], Path, Path]:
    spec = VARIANTS[variant]
    epochs = int(spec.get("epochs", epochs))
    view_config = RUNS_ROOT / "views" / f"k{k}" / short / "config.yaml"
    ckpt = CHECKPOINT_ROOT / "adapter_centric" / f"{variant}_{tag}" / short / "fusion_ac.pt"
    log = RUNS_ROOT / "adapter_centric" / "logs" / f"{variant}_{tag}_{short}_train.log"
    cmd = [
        str(PY_MAIN), "experiments/qwen35_fusion/arch/train_adapter_centric.py",
        "--base-config", str(view_config),
        "--labels", str(LABELS_LIBERO90_V2),
        "--output", str(ckpt),
        "--adapter-mode", spec["adapter_mode"],
        "--action-mode", spec["action_mode"],
        "--epochs", str(epochs),
        "--batch-size", "8",
        "--num-workers", "2",
        "--adapter-lr", str(spec["adapter_lr"]),
        "--interface-lr", str(spec["interface_lr"]),
        "--action-lr", str(spec["action_lr"]),
        "--residual-lr", str(spec["residual_lr"]),
        "--lowrank-lr", str(spec.get("lowrank_lr", 1e-4)),
        "--lowrank-rank", str(spec.get("lowrank_rank", 32)),
        "--seed", str(seed),
        "--device", "cuda",
    ]
    for key, flag in (
        ("use_position", "--adapter-use-position"),
        ("use_film", "--adapter-use-film"),
        ("use_query", "--adapter-use-query"),
        ("action_use_hidden", "--action-use-hidden"),
        ("action_use_output", "--action-use-output"),
    ):
        if key in spec:
            cmd.append(flag if spec[key] else flag.replace("--", "--no-", 1))
    return cmd, ckpt, log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="retrain even if checkpoint exists")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=list(COMPLEX_TASKS), default=list(COMPLEX_TASKS))
    args = parser.parse_args()

    tag = f"k{args.k}" if args.seed == 8 else f"k{args.k}_s{args.seed}"
    log_dir = RUNS_ROOT / "adapter_centric" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        t0 = time.time()
        checkpoints = {}
        for short in args.tasks:
            cmd, ckpt, log = build_train_command(
                variant, short, args.k, args.epochs, args.seed, tag
            )
            checkpoints[short] = ckpt
            if ckpt.exists() and not args.force:
                print(f"[{variant} k={args.k}] reuse {ckpt}", flush=True)
                continue
            if ckpt.exists() and args.force:
                ckpt.unlink()
            print(f"[{variant} k={args.k}] train {short}", flush=True)
            with open(log, "w") as handle:
                result = subprocess.run(
                    cmd, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT
                )
            if result.returncode != 0:
                raise RuntimeError(
                    f"training failed for {variant} {short}; see {log}"
                )
        if args.skip_eval:
            print(f"[{variant}] training done; eval skipped", flush=True)
            continue
        name = f"ac_{variant}_{tag}"
        tpl = str(
            CHECKPOINT_ROOT / "adapter_centric" / f"{variant}_{tag}" / "{short}" / "fusion_ac.pt"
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
        print(f"[{variant} k={args.k}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
