"""Evaluate a checkpoint that has a NEW 41st embedding row (index 40) on ONE
libero_90 task, with per-episode records.

Thin wrapper around ``eval_unseen.py``'s functions so we can evaluate a single
task (e.g. the one we fine-tuned) instead of all 90 tasks.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.unseen_task_eval.eval_unseen import (
    _initialize_worker, _evaluate_task, _summarize, _file_digest)
from utils.libero_env_roll_jepa import get_task_suite

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task_suite", default="libero_90")
    ap.add_argument("--task_name", required=True)
    ap.add_argument("--fixed_task_id", type=int, required=True)
    ap.add_argument("--num_trials", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    suite = get_task_suite(args.task_suite)
    names = [suite.get_task(i).name for i in range(suite.n_tasks)]
    if args.task_name not in names:
        raise SystemExit(f"task {args.task_name} not in {args.task_suite}")
    task_index = names.index(args.task_name)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    task_names = list(ck["task_names"])
    if args.fixed_task_id < 0 or args.fixed_task_id >= len(task_names):
        raise SystemExit(f"fixed_task_id {args.fixed_task_id} not in [0,{len(task_names)-1}]")
    del ck

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    num_workers = min(args.num_workers, args.num_trials)
    _initialize_worker(args.config, args.checkpoint, args.task_suite, str(out),
                       args.max_steps, args.seed, args.fixed_task_id)
    chunks = min(args.num_trials, num_workers)
    records = []
    for c in range(chunks):
        start = c * args.num_trials // chunks
        end = (c + 1) * args.num_trials // chunks
        res = _evaluate_task((task_index, start, end))
        records.extend(res["records"])
    records.sort(key=lambda r: r["episode_index"])
    with open(out / "episode_results.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    successes = sum(1 for r in records if r["success"])
    summary = {
        "fixed_task_id": args.fixed_task_id,
        "num_trials_per_task": args.num_trials,
        "task_count": 1,
        "total_successes": successes,
        "total_episodes": len(records),
        "success_rate": successes / max(len(records), 1),
        "complete": len(records) == args.num_trials,
        "incomplete_tasks": [] if len(records) == args.num_trials else ["0"],
        "failed_jobs": [],
        "tasks": {"0": {
            "task_index": task_index,
            "task_name": args.task_name,
            "task_description": records[0]["task_description"] if records else None,
            "episodes": len(records),
            "successes": successes,
            "success_rate": successes / max(len(records), 1),
        }},
        "task_name": args.task_name,
        "task_index": task_index,
    }
    (out / "success_rates.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    meta = {
        "task_suite": args.task_suite, "task_name": args.task_name,
        "task_index": task_index, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _file_digest(args.checkpoint),
        "fixed_task_id": args.fixed_task_id, "num_trials": args.num_trials,
        "seed": args.seed, "finished_at": datetime.now().isoformat(timespec="seconds"),
        "total_successes": summary["total_successes"],
        "total_episodes": summary["total_episodes"],
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: summary[k] for k in ("task_name", "fixed_task_id",
          "total_successes", "total_episodes", "complete")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
