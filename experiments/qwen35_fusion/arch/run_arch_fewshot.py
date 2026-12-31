"""Few-shot adaptation + closed-loop evaluation for the new architectures."""

from __future__ import annotations

import argparse
import json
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


def build_command(arch: str, short: str, k: int, epochs: int) -> tuple[list[str], Path, str]:
    wrist_view = RUNS_ROOT / "views" / f"k{k}" / short / "config.yaml"
    mv_view = RUNS_ROOT / "mv_views" / f"k{k}" / short / "config.yaml"
    if arch == "tca":
        ckpt = CHECKPOINT_ROOT / f"fewshot_tca_k{k}" / short / "fusion_tca.pt"
        log_name = f"tca_k{k}_{short}_train.log"
        cmd = [
            str(PY_MAIN), "experiments/qwen35_fusion/arch/train_tca.py",
            "--base-config", str(wrist_view),
            "--labels", str(LABELS_LIBERO90_V2),
            "--init-checkpoint", str(CHECKPOINT_ROOT / "tca40/fusion_tca.pt"),
            "--output", str(ckpt),
            "--epochs", str(epochs), "--batch-size", "8", "--num-workers", "2",
            "--lr", "2e-5", "--conditioner-lr", "1e-4", "--seed", "8", "--device", "cuda",
        ]
    elif arch in ("multiview", "temporal"):
        ckpt = CHECKPOINT_ROOT / f"fewshot_{arch}_k{k}" / short / f"fusion_{arch}.pt"
        log_name = f"{arch}_k{k}_{short}_train.log"
        base_ckpt = CHECKPOINT_ROOT / f"{arch}40" / (
            "fusion_mv.pt" if arch == "multiview" else "fusion_temporal.pt"
        )
        cmd = [
            str(PY_MAIN), "experiments/qwen35_fusion/arch/train_multiview.py",
            "--mode", arch,
            "--data-config", str(mv_view),
            "--labels", str(LABELS_LIBERO90_V2),
            "--init-checkpoint", str(base_ckpt),
            "--output", str(ckpt),
            "--epochs", str(epochs), "--batch-size", "8", "--num-workers", "2",
            "--lr", "1e-4", "--base-lr", "2e-5", "--interface-lr", "1e-4",
            "--train-base", "--seed", "8", "--device", "cuda",
        ]
        if arch == "temporal":
            cmd += ["--history-len", "3"]
    elif arch == "flowvq":
        ckpt = CHECKPOINT_ROOT / f"fewshot_flow_k{k}" / short / "fusion_flow.pt"
        log_name = f"flowvq_k{k}_{short}_train.log"
        cmd = [
            str(PY_MAIN), "experiments/qwen35_fusion/arch/train_flow.py",
            "--data-config", str(mv_view),
            "--labels", str(LABELS_LIBERO90_V2),
            "--init-checkpoint", str(CHECKPOINT_ROOT / "flow40/fusion_flow.pt"),
            "--output", str(ckpt),
            "--epochs", str(epochs), "--batch-size", "8", "--num-workers", "2",
            "--flow-lr", "1e-4", "--value-lr", "1e-4", "--lr", "2e-5",
            "--interface-lr", "1e-4", "--value-target", "return_to_go",
            "--gamma", "0.99", "--train-base", "--seed", "8", "--device", "cuda",
        ]
    else:
        raise ValueError(arch)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    return cmd, ckpt, log_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", nargs="+", choices=["tca", "multiview", "temporal", "flowvq"], required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=500)
    args = parser.parse_args()

    log_dir = RUNS_ROOT / "fewshot_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for arch in args.arch:
        t0 = time.time()
        for short, task in COMPLEX_TASKS.items():
            cmd, ckpt, log_name = build_command(arch, short, args.k, args.epochs)
            if ckpt.exists():
                print(f"[{arch} k={args.k}] reuse {ckpt}", flush=True)
                continue
            print(f"[{arch} k={args.k}] train {short}", flush=True)
            with open(log_dir / log_name, "w") as handle:
                result = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode != 0:
                raise RuntimeError(f"training failed for {arch} {short}; see {log_dir / log_name}")
        kind = "flow" if arch == "flowvq" else arch
        tpl = str(
            CHECKPOINT_ROOT
            / (
                f"fewshot_{kind}_k{args.k}/{{short}}/"
                + ("fusion_tca.pt" if arch == "tca" else f"fusion_{kind}.pt")
            )
        )
        evals = [(f"{arch}_k{args.k}",)]
        if arch == "flowvq":
            evals = [
                (f"flowvq_k{args.k}_K1", "1", "8"),
                (f"flowvq_k{args.k}_K8Q", "8", "8"),
            ]
        for item in evals:
            name = item[0]
            eval_cmd = [
                str(PY_MAIN), "experiments/qwen35_fusion/arch/run_arch_eval.py",
                "--checkpoint-template", tpl,
                "--name", name,
                "--tasks", *COMPLEX_TASKS.keys(),
                "--trials", str(args.trials),
                "--max-steps", str(args.max_steps),
            ]
            if len(item) > 1:
                eval_cmd += ["--flow-samples", item[1], "--flow-steps", item[2]]
            print(f"[{arch} k={args.k}] eval {name}", flush=True)
            subprocess.run(eval_cmd, cwd=PROJECT_ROOT, check=True)
        print(f"[{arch} k={args.k}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
