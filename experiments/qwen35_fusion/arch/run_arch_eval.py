"""Launch per-task closed-loop evaluations for an architecture checkpoint."""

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
    COMPLEX_TASKS,
    LABELS_LIBERO90_V2,
    RUNS_ROOT,
)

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-template", default=None,
                        help="per-task checkpoint path template with {short}")
    parser.add_argument("--name", required=True)
    parser.add_argument("--tasks", nargs="+", default=list(COMPLEX_TASKS))
    parser.add_argument("--labels", type=Path, default=LABELS_LIBERO90_V2)
    parser.add_argument("--suite", default="libero_90")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--flow-samples", type=int, default=None)
    parser.add_argument("--flow-steps", type=int, default=None)
    parser.add_argument("--output-root", type=Path, default=RUNS_ROOT / "eval")
    args = parser.parse_args()

    out_root = args.output_root / args.name
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir = RUNS_ROOT / "eval_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    procs = []
    task_names = {}
    for short in args.tasks:
        if short in COMPLEX_TASKS:
            task_name = COMPLEX_TASKS[short]
        else:
            task_name = short
        task_names[short] = task_name
        if args.checkpoint_template:
            checkpoint = Path(args.checkpoint_template.format(short=short))
        elif args.checkpoint is not None:
            checkpoint = args.checkpoint
        else:
            raise SystemExit("provide --checkpoint or --checkpoint-template")
        out_dir = out_root / short
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = out_dir / "success_rates.json"
        if summary.exists():
            continue
        logf = open(log_dir / f"{args.name}_{short}.log", "w")
        cmd = [
            str(PY_LIBERO), "experiments/qwen35_fusion/arch/eval_arch.py",
            "--checkpoint", str(checkpoint),
            "--labels", str(args.labels),
            "--suite", args.suite,
            "--task_names", task_name,
            "--num_trials", str(args.trials),
            "--max_steps", str(args.max_steps),
            "--seed", str(args.seed),
            "--output_dir", str(out_dir),
        ]
        if args.flow_samples is not None:
            cmd += ["--flow_samples", str(args.flow_samples)]
        if args.flow_steps is not None:
            cmd += ["--flow_steps", str(args.flow_steps)]
        procs.append((short, subprocess.Popen(
            cmd, cwd=PROJECT_ROOT, env=EVAL_ENV, stdout=logf, stderr=subprocess.STDOUT
        ), logf))
    failures = []
    for short, proc, logf in procs:
        rc = proc.wait()
        logf.close()
        if rc != 0:
            failures.append(f"{short}:rc={rc}")

    tasks, total_s, total_e = {}, 0, 0
    for short, task_name in task_names.items():
        sp = out_root / short / "success_rates.json"
        if sp.exists():
            data = json.loads(sp.read_text())
            tasks[short] = {
                "task_name": task_name,
                "successes": data["total_successes"],
                "episodes": data["total_episodes"],
                "plan_latency_ms_mean": data.get("plan_latency_ms_mean"),
            }
            total_s += data["total_successes"]
            total_e += data["total_episodes"]
        else:
            tasks[short] = {"task_name": task_name, "error": "missing summary"}
    payload = {
        "name": args.name,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "checkpoint_template": args.checkpoint_template,
        "trials": args.trials,
        "flow_samples": args.flow_samples,
        "flow_steps": args.flow_steps,
        "total_successes": total_s,
        "total_episodes": total_e,
        "success_rate": total_s / max(total_e, 1),
        "tasks": tasks,
        "failed_eval": failures,
        "elapsed_seconds": time.time() - t0,
    }
    (out_root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"[{args.name}] {total_s}/{total_e} = {payload['success_rate']*100:.1f}% "
        f"in {payload['elapsed_seconds']:.0f}s failures={failures}",
        flush=True,
    )


if __name__ == "__main__":
    main()
