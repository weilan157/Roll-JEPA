"""Serial latency re-measurement for D0-D3 (one condition at a time).

The main 12-task sweep runs five evaluators in parallel on one GPU and was
launched while cache building/training was still running.  Those numbers are
useful as a record of the actual sweep but are not a controlled latency
comparison across conditions.  This script runs a short closed-loop benchmark
sequentially with no other GPU jobs, for D0..D3, on the same task and seeds.
"""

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

from experiments.qwen35_fusion.oracle.blind_suite import load_suite, task_spec  # noqa: E402
from experiments.qwen35_fusion.oracle.run_oracle import (  # noqa: E402
    DEFAULT_GEOMETRY_CHECKPOINT,
    DEFAULT_ZERO_SHOT_CHECKPOINT,
    EVAL_ENV,
    PY_LIBERO,
)

DEFAULT_ROOT = PROJECT_ROOT / "experiments/qwen35_fusion/runs/oracle/latency"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments/qwen35_fusion/results/oracle_latency_serial.json"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return float(ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1)))])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", default="b1_front_mug")
    parser.add_argument("--conditions", nargs="+", default=["D0", "D1", "D2", "D3"])
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-checkpoint", type=Path, default=DEFAULT_ZERO_SHOT_CHECKPOINT)
    parser.add_argument("--geometry-checkpoint", type=Path, default=DEFAULT_GEOMETRY_CHECKPOINT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    suite = load_suite()
    entry = task_spec(args.task_id)
    assert entry["task_name"] in {t["task_name"] for t in suite["tasks"]}
    log_dir = args.output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for condition in args.conditions:
        out_dir = args.output_root / condition
        summary_path = out_dir / "summary.json"
        if summary_path.exists() and not args.force:
            print(f"[{condition}] reusing {summary_path}", flush=True)
        else:
            out_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{condition}_{args.task_id}.log"
            cmd = [
                str(PY_LIBERO),
                "experiments/qwen35_fusion/oracle/eval_oracle.py",
                "--task-id",
                args.task_id,
                "--condition",
                condition,
                "--trials",
                str(args.trials),
                "--max-steps",
                str(args.max_steps),
                "--seed",
                str(args.seed),
                "--base-checkpoint",
                str(args.base_checkpoint),
                "--output-dir",
                str(out_dir),
            ]
            if condition in ("D2", "D3"):
                cmd += ["--geometry-checkpoint", str(args.geometry_checkpoint)]
            print(f"[{condition}] running: {' '.join(cmd)}", flush=True)
            started = time.perf_counter()
            with open(log_path, "w") as handle:
                subprocess.run(cmd, cwd=PROJECT_ROOT, env=EVAL_ENV, stdout=handle, stderr=subprocess.STDOUT, check=True)
            print(f"[{condition}] finished in {time.perf_counter()-started:.1f}s log={log_path}", flush=True)
        data = json.loads(summary_path.read_text())
        plans = [
            float(value)
            for record in data.get("records", [])
            for value in record.get("plan_latencies_ms", [])
        ]
        first = [float(record["first_action_latency_ms"]) for record in data.get("records", [])]
        first_total = sum(first)
        subsequent_mean = (
            (sum(plans) - first_total) / (len(plans) - len(first))
            if len(plans) > len(first)
            else 0.0
        )
        results[condition] = {
            "successes": int(data["successes"]),
            "episodes": int(data["episodes"]),
            "plan_calls": len(plans),
            "plan_latency_ms_mean": float(sum(plans) / max(len(plans), 1)),
            "plan_latency_ms_p50": _percentile(plans, 0.50),
            "plan_latency_ms_p95": _percentile(plans, 0.95),
            "plan_latency_ms_p99": _percentile(plans, 0.99),
            "first_action_latencies_ms": [round(float(v), 1) for v in first],
            "first_action_latency_ms_mean": float(sum(first) / max(len(first), 1)),
            "first_action_latency_ms_p95": _percentile(first, 0.95),
            "subsequent_plan_latency_ms_mean": float(subsequent_mean),
            "policy_latency_ms_mean": data.get("policy_latency_ms_mean"),
            "oracle_latency_ms_mean": data.get("oracle_latency_ms_mean"),
            "episode_wall_time_s_mean": data.get("episode_wall_time_s_mean"),
            "summary": str(summary_path),
        }

    payload = {
        "task_id": args.task_id,
        "task_name": entry["task_name"],
        "protocol": {
            "trials": args.trials,
            "max_steps": args.max_steps,
            "warmup_steps": 10,
            "execution_horizon": 9,
            "seed": args.seed,
            "serial_no_other_gpu_jobs": True,
            "note": (
                "first_action_latency includes the first model forward / cold CUDA "
                "initialization; subsequent_plan_latency_ms_mean excludes it"
            ),
        },
        "conditions": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {args.output}")
    print("| condition | plan mean | plan p50 | plan p95 | plan p99 | subsequent mean | first mean | first p95 | wall s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for condition, data in results.items():
        print(
            f"| {condition} | {data['plan_latency_ms_mean']:.2f} | "
            f"{data['plan_latency_ms_p50']:.2f} | {data['plan_latency_ms_p95']:.2f} | "
            f"{data['plan_latency_ms_p99']:.2f} | {data['subsequent_plan_latency_ms_mean']:.2f} | "
            f"{data['first_action_latency_ms_mean']:.1f} | {data['first_action_latency_ms_p95']:.1f} | "
            f"{data['episode_wall_time_s_mean']:.1f} |"
        )


if __name__ == "__main__":
    main()
