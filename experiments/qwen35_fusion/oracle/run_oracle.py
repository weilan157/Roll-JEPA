"""Run D0-D3 oracle diagnostics over the frozen blind suite and aggregate."""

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

from experiments.qwen35_fusion.oracle.blind_suite import load_suite  # noqa: E402

# Keep this runner importable from the non-LIBERO venv: it only orchestrates
# subprocesses and must not import eval_oracle (which imports LIBERO/robosuite).
DEFAULT_ZERO_SHOT_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints/arch_complex/adapter_centric/zeroshot_lowrank_low/fusion_ac.pt"
)
DEFAULT_GEOMETRY_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints/arch_complex/oracle/geometry_lowrank/adapter.pt"
)

PY_LIBERO = PROJECT_ROOT / ".venv-libero/bin/python"
LIBERO_ROOT = Path(os.environ.get("ROLL_JEPA_LIBERO_ROOT", "/home/weiqi/datasets/roll-jepa"))
EVAL_ENV = dict(os.environ)
EVAL_ENV.update({
    "LIBERO_HOME": os.environ.get("LIBERO_HOME", str(LIBERO_ROOT / "LIBERO-master")),
    "LIBERO_CONFIG_PATH": os.environ.get(
        "LIBERO_CONFIG_PATH", str(LIBERO_ROOT / "libero_dataset_hdf5_224/libero_config")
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


def _percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))])


def _aggregate(condition_dir: Path, task_entries: list[dict]) -> dict:
    tasks = {}
    records = []
    for entry in task_entries:
        summary_path = condition_dir / entry["id"] / "summary.json"
        if not summary_path.exists():
            tasks[entry["id"]] = {"error": "missing summary"}
            continue
        data = json.loads(summary_path.read_text())
        tasks[entry["id"]] = {
            "task_name": entry["task_name"],
            "categories": entry["categories"],
            "successes": data["successes"],
            "episodes": data["episodes"],
            "plan_latency_ms_p50": data.get("plan_latency_ms_p50"),
            "plan_latency_ms_p95": data.get("plan_latency_ms_p95"),
            "first_action_latency_ms_mean": data.get("first_action_latency_ms_mean"),
            "episode_wall_time_s_mean": data.get("episode_wall_time_s_mean"),
        }
        records.extend(data.get("records", []))
    successes = sum(int(r["success"]) for r in records)
    episodes = len(records)
    pooled_plans = [
        float(v)
        for record in records
        for v in record.get("plan_latencies_ms", [])
    ]
    first = [float(r["first_action_latency_ms"]) for r in records]
    wall = [float(r["episode_wall_time_s"]) for r in records]
    categories = sorted({c for entry in task_entries for c in entry["categories"]})
    category_summary = {}
    for category in categories:
        cat_records = [r for r in records if category in next(
            e["categories"] for e in task_entries if e["id"] == r["task_id"]
        )]
        category_summary[category] = {
            "successes": sum(int(r["success"]) for r in cat_records),
            "episodes": len(cat_records),
        }
    return {
        "condition": condition_dir.name,
        "total_successes": successes,
        "total_episodes": episodes,
        "success_rate": successes / max(episodes, 1),
        "plan_calls": len(pooled_plans),
        "plan_latency_ms_p50": _percentile(pooled_plans, 0.50),
        "plan_latency_ms_p95": _percentile(pooled_plans, 0.95),
        "plan_latency_ms_p99": _percentile(pooled_plans, 0.99),
        "first_action_latency_ms_mean": float(sum(first) / max(len(first), 1)),
        "first_action_latency_ms_p95": _percentile(first, 0.95),
        "episode_wall_time_s_mean": float(sum(wall) / max(len(wall), 1)),
        "categories": category_summary,
        "tasks": tasks,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", choices=["D0", "D1", "D2", "D3"], default=["D0", "D1"])
    parser.add_argument("--task-ids", nargs="+", default=None)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "experiments/qwen35_fusion/runs/oracle")
    parser.add_argument("--base-checkpoint", type=Path, default=DEFAULT_ZERO_SHOT_CHECKPOINT)
    parser.add_argument("--geometry-checkpoint", type=Path, default=DEFAULT_GEOMETRY_CHECKPOINT)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    suite = load_suite()
    entries = suite["tasks"]
    if args.task_ids:
        wanted = set(args.task_ids)
        entries = [e for e in entries if e["id"] in wanted]
    log_dir = args.output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    for condition in args.conditions:
        condition_dir = args.output_root / condition
        condition_dir.mkdir(parents=True, exist_ok=True)
        pending = []
        for entry in entries:
            out_dir = condition_dir / entry["id"]
            summary_path = out_dir / "summary.json"
            if args.skip_eval or (summary_path.exists() and not args.force):
                continue
            pending.append(entry)
        print(f"[{condition}] pending tasks={len(pending)}", flush=True)
        running = []
        for entry in pending:
            out_dir = condition_dir / entry["id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{condition}_{entry['id']}.log"
            log_handle = open(log_path, "w")
            cmd = [
                str(PY_LIBERO), "experiments/qwen35_fusion/oracle/eval_oracle.py",
                "--task-id", entry["id"],
                "--condition", condition,
                "--trials", str(args.trials),
                "--max-steps", str(args.max_steps),
                "--seed", str(args.seed),
                "--base-checkpoint", str(args.base_checkpoint),
                "--output-dir", str(out_dir),
            ]
            if condition in ("D2", "D3"):
                cmd += ["--geometry-checkpoint", str(args.geometry_checkpoint)]
            proc = subprocess.Popen(
                cmd, cwd=PROJECT_ROOT, env=EVAL_ENV, stdout=log_handle, stderr=subprocess.STDOUT
            )
            running.append((entry, proc, log_handle, log_path))
            while len(running) >= args.parallel:
                done = []
                for item in running:
                    if item[1].poll() is not None:
                        done.append(item)
                if not done:
                    time.sleep(0.5)
                    continue
                for item in done:
                    entry2, proc2, handle2, path2 = item
                    rc = proc2.wait()
                    handle2.close()
                    running.remove(item)
                    if rc != 0:
                        print(f"[{condition}] FAILED {entry2['id']} rc={rc} log={path2}", flush=True)
            # keep looping
        failures = []
        for entry, proc, handle, path in list(running):
            rc = proc.wait()
            handle.close()
            if rc != 0:
                failures.append(entry["id"])
                print(f"[{condition}] FAILED {entry['id']} rc={rc} log={path}", flush=True)
        if not args.skip_eval:
            summary = _aggregate(condition_dir, entries)
            summary["failed_eval"] = failures
            (condition_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
            )
            print(
                f"[{condition}] {summary['total_successes']}/{summary['total_episodes']} "
                f"success={summary['success_rate']*100:.1f}% "
                f"plan_p50={summary['plan_latency_ms_p50']:.2f}ms "
                f"plan_p95={summary['plan_latency_ms_p95']:.2f}ms "
                f"first_ms={summary['first_action_latency_ms_mean']:.2f} "
                f"failures={failures}",
                flush=True,
            )


if __name__ == "__main__":
    main()
