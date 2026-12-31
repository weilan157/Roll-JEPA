"""Few-shot adaptation of the existing Qwen fusion policy on complex tasks."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    BASE_CHECKPOINT,
    BASE_INTERFACE,
    CHECKPOINT_ROOT,
    COMPLEX_TASKS,
    LABELS_LIBERO90_V2,
    RUNS_ROOT,
)

PY_MAIN = PROJECT_ROOT / ".venv/bin/python"
PY_LIBERO = PROJECT_ROOT / ".venv-libero/bin/python"
LIBERO_ROOT = Path(
    os.environ.get("ROLL_JEPA_LIBERO_ROOT", "/home/weiqi/datasets/roll-jepa")
)
EVAL_ENV = dict(os.environ)
EVAL_ENV.update({
    "LIBERO_HOME": os.environ.get("LIBERO_HOME", str(LIBERO_ROOT / "LIBERO-master")),
    "LIBERO_CONFIG_PATH": os.environ.get(
        "LIBERO_CONFIG_PATH",
        str(LIBERO_ROOT / "libero_dataset_hdf5_224/libero_config"),
    ),
    "MUJOCO_GL": "osmesa",
    "PYOPENGL_PLATFORM": "osmesa",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONPATH": ":".join([
        str(PROJECT_ROOT),
        str(LIBERO_ROOT / "LIBERO-master"),
        str(LIBERO_ROOT / "libero_dataset_hdf5_224"),
    ]),
})

RECIPES = {
    "strong": {
        "trainable": "interface_adapter_action",
        "epochs": 10,
        "lr": 2e-5,
        "interface_lr": 1e-4,
    },
    "standard": {
        "trainable": "interface_adapter",
        "epochs": 3,
        "lr": 2e-5,
        "interface_lr": None,
    },
}


def run_training(short: str, task: str, k: int, recipe_name: str) -> Path:
    recipe = RECIPES[recipe_name]
    view_config = RUNS_ROOT / "views" / f"k{k}" / short / "config.yaml"
    ckpt_dir = CHECKPOINT_ROOT / f"baseline_{recipe_name}_k{k}" / short
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output = ckpt_dir / "fusion_checkpoint.pt"
    if output.exists():
        return output
    log = RUNS_ROOT / "baseline_logs" / f"train_{recipe_name}_k{k}_{short}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PY_MAIN), "experiments/qwen35_fusion/train_qwen_fusion.py",
        "--mode", "finetune",
        "--base_config", str(view_config),
        "--base_checkpoint", str(BASE_CHECKPOINT),
        "--labels", str(LABELS_LIBERO90_V2),
        "--interface", str(BASE_INTERFACE),
        "--trainable", recipe["trainable"],
        "--epochs", str(recipe["epochs"]),
        "--batch_size", "8",
        "--num_workers", "2",
        "--lr", str(recipe["lr"]),
        "--seed", "8",
        "--device", "cuda",
        "--output", str(output),
    ]
    if recipe["interface_lr"] is not None:
        cmd += ["--interface_lr", str(recipe["interface_lr"])]
    with open(log, "w") as handle:
        result = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"training failed: {short} k={k}; see {log}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", nargs="+", type=int, default=[3])
    parser.add_argument("--recipe", choices=list(RECIPES), default="strong")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=8)
    args = parser.parse_args()

    for k in args.ks:
        name = f"baseline_{args.recipe}_k{k}"
        out_root = RUNS_ROOT / "eval" / name
        out_root.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        ckpts = {}
        for short, task in COMPLEX_TASKS.items():
            print(f"[{name}] train {short}", flush=True)
            ckpts[short] = run_training(short, task, k, args.recipe)
        procs = []
        for short, task in COMPLEX_TASKS.items():
            ckpt = ckpts[short]
            out_dir = out_root / short
            out_dir.mkdir(parents=True, exist_ok=True)
            summary = out_dir / "success_rates.json"
            if summary.exists():
                continue
            logf = open(RUNS_ROOT / "baseline_logs" / f"eval_{name}_{short}.log", "w")
            cmd = [
                str(PY_LIBERO), "experiments/qwen35_fusion/eval_libero90_fusion.py",
                "--checkpoint", str(ckpt),
                "--labels", str(LABELS_LIBERO90_V2),
                "--suite", "libero_90",
                "--task_names", task,
                "--num_trials", str(args.trials),
                "--max_steps", str(args.max_steps),
                "--seed", str(args.seed),
                "--output_dir", str(out_dir),
            ]
            procs.append((short, task, subprocess.Popen(
                cmd, cwd=PROJECT_ROOT, env=EVAL_ENV, stdout=logf, stderr=subprocess.STDOUT
            ), logf))
        failures = []
        for short, task, proc, logf in procs:
            rc = proc.wait()
            logf.close()
            if rc != 0:
                failures.append(f"{short}:rc={rc}")
        tasks = {}
        total_s = total_e = 0
        for short, task in COMPLEX_TASKS.items():
            sp = out_root / short / "success_rates.json"
            if sp.exists():
                data = json.loads(sp.read_text())
                tasks[short] = {
                    "task_name": task,
                    "successes": data["total_successes"],
                    "episodes": data["total_episodes"],
                }
                total_s += data["total_successes"]
                total_e += data["total_episodes"]
            else:
                tasks[short] = {"task_name": task, "error": "missing summary"}
        result = {
            "name": name,
            "k": k,
            "recipe": RECIPES[args.recipe],
            "trials": args.trials,
            "total_successes": total_s,
            "total_episodes": total_e,
            "success_rate": total_s / max(total_e, 1),
            "tasks": tasks,
            "failed_eval": failures,
            "elapsed_seconds": time.time() - t0,
        }
        (out_root / "summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"[{name}] {total_s}/{total_e} = {result['success_rate']*100:.1f}% "
              f"in {result['elapsed_seconds']:.0f}s failures={failures}", flush=True)


if __name__ == "__main__":
    main()
