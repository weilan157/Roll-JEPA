"""Evaluate a trained Roll-JEPA checkpoint on UNSEEN LIBERO tasks.

The base policy was trained on the 40 tasks of libero_goal/spatial/object/10.
``libero_90`` contains 90 completely unseen tasks (none of them are in the
training set).  This script re-uses the repository evaluator but does NOT
modify any existing training/evaluation file.

What it does:
  * loads the evaluation task suite, by default ``libero_90``;
  * forces the model's task_id to a fixed value (default 0), because unseen
    tasks have no task embedding in the trained 40-task table;
  * writes per-episode records and a summary to a dedicated output directory.

Outputs (under ``--output_dir``):
  * ``episode_results.jsonl`` : one JSON line per evaluated episode
    (task_index, task_name, task_id, seed, initial_state_index, success, ...);
  * ``success_rates.json``    : aggregated summary, strict ``complete`` flag;
  * ``config_snapshot.yaml``  : copy of the config used (if readable);
  * ``run_meta.json``         : command-line settings and checkpoint digest.

Typical usage:
    python experiments/unseen_task_eval/eval_unseen.py \\
      --config checkpoints/roll_jepa_40tasks/config_roll_jepa.yaml \\
      --checkpoint checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt \\
      --task_suite libero_90 --num_trials 10 --num_workers 4 --seed 8
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from datetime import datetime
from pathlib import Path
import shutil
import sys

import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.training import set_seed, validate_proprio_mode
from eval_roll_jepa import LiberoJEPA5BPTTEvaluator
from utils.libero_env_roll_jepa import create_libero_env, get_task_suite


def _file_digest(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _build_work_items(task_count, num_trials, num_workers):
    worker_count = min(num_workers, task_count * num_trials)
    chunks_per_task = min(num_trials, (worker_count + task_count - 1) // task_count)
    items = []
    for task_index in range(task_count):
        for chunk_index in range(chunks_per_task):
            start = chunk_index * num_trials // chunks_per_task
            end = (chunk_index + 1) * num_trials // chunks_per_task
            items.append((task_index, start, end))
    return worker_count, items


def _initialize_worker(config_path, checkpoint_path, task_suite_name, output_dir,
                       max_steps, seed, fixed_task_id):
    global _WORKER_EVALUATOR, _WORKER_MAX_STEPS, _WORKER_SEED, _WORKER_FIXED_TASK_ID
    torch.set_num_threads(1)
    set_seed(seed)
    _WORKER_EVALUATOR = LiberoJEPA5BPTTEvaluator(
        config_path, checkpoint_path, task_suite_name, seed
    )
    _WORKER_EVALUATOR.output_dir = Path(output_dir)
    _WORKER_MAX_STEPS = max_steps
    _WORKER_SEED = seed
    _WORKER_FIXED_TASK_ID = fixed_task_id


_WORKER_EVALUATOR = None
_WORKER_MAX_STEPS = 0
_WORKER_SEED = 0
_WORKER_FIXED_TASK_ID = 0


def _evaluate_task(work_item):
    """Evaluate one (task, episode range) chunk; return per-episode records."""
    task_index, episode_start, episode_end = work_item
    ev = _WORKER_EVALUATOR
    task = ev.task_suite.get_task(task_index)
    env, task_description = create_libero_env(
        task, resolution=ev.config.inference.get(
            "render_resolution", ev.config.dataset.image_size[0])
    )
    initial_states = ev.task_suite.get_task_init_states(task_index)
    max_steps = _WORKER_MAX_STEPS or 500
    records = []
    try:
        for episode in range(episode_start, episode_end):
            seed = _WORKER_SEED + task_index * 100_000 + episode
            set_seed(seed)
            success, _ = ev.run_episode(
                env, _WORKER_FIXED_TASK_ID, initial_states[episode], max_steps,
                save_video=False,
            )
            records.append({
                "task_index": task_index,
                "task_name": task.name,
                "task_description": task_description,
                "task_id": _WORKER_FIXED_TASK_ID,
                "episode_index": episode,
                "initial_state_index": episode,
                "seed": seed,
                "success": bool(success),
            })
    finally:
        env.close()
    return {
        "task_index": task_index, "task_name": task.name,
        "task_description": task_description,
        "chunk_start": episode_start, "chunk_end": episode_end,
        "records": records,
    }


def _summarize(task_count, num_trials, records, failed, fixed_task_id):
    """Build a strict summary: every task must have exactly num_trials records."""
    by_task = {}
    for r in records:
        by_task.setdefault(r["task_index"], []).append(r)
    tasks = {}
    for task_index in range(task_count):
        recs = by_task.get(task_index, [])
        name = recs[0]["task_name"] if recs else None
        desc = recs[0]["task_description"] if recs else None
        episodes = len(recs)
        successes = sum(1 for r in recs if r["success"])
        tasks[str(task_index)] = {
            "task_index": task_index,
            "task_name": name,
            "task_description": desc,
            "episodes": episodes,
            "successes": successes,
            "success_rate": (successes / episodes) if episodes else 0.0,
        }
    episodes_per_task = {k: v["episodes"] for k, v in tasks.items()}
    complete = (
        len(tasks) == task_count
        and all(e == num_trials for e in episodes_per_task.values())
        and not failed
    )
    total_s = sum(v["successes"] for v in tasks.values())
    total_e = sum(v["episodes"] for v in tasks.values())
    return {
        "fixed_task_id": fixed_task_id,
        "num_trials_per_task": num_trials,
        "task_count": task_count,
        "total_successes": total_s,
        "total_episodes": total_e,
        "success_rate": total_s / max(total_e, 1),
        "complete": complete,
        "incomplete_tasks": [
            k for k, e in episodes_per_task.items() if e != num_trials
        ],
        "failed_jobs": failed,
        "tasks": tasks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task_suite", default="libero_90",
                    choices=["libero_90", "libero_goal", "libero_spatial",
                             "libero_object", "libero_10"])
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--num_trials", type=int, default=10)
    ap.add_argument("--max_tasks", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--fixed_task_id", type=int, default=0,
                    help="Task embedding id used for unseen tasks")
    ap.add_argument("--output_dir", default=None)
    args = ap.parse_args()

    if args.num_workers < 1:
        ap.error("--num_workers must be >= 1")
    if args.num_trials < 1:
        ap.error("--num_trials must be >= 1")
    if args.max_tasks < 0:
        ap.error("--max_tasks must be >= 0")

    cfg = OmegaConf.load(args.config)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_proprio_mode(cfg, ck)
    task_names = list(ck["task_names"])
    if args.fixed_task_id < 0 or args.fixed_task_id >= len(task_names):
        ap.error(
            f"--fixed_task_id must be in [0, {len(task_names) - 1}], "
            f"got {args.fixed_task_id}"
        )
    fixed = args.fixed_task_id
    del ck

    suite = get_task_suite(args.task_suite)
    task_count = suite.n_tasks if args.max_tasks <= 0 else min(args.max_tasks, suite.n_tasks)
    if args.output_dir:
        out = Path(args.output_dir)
    else:
        out = (PROJECT_ROOT / "experiments/unseen_task_eval/results"
               / args.task_suite / f"seed_{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    # Save config snapshot and run metadata for reproducibility.
    if Path(args.config).is_file():
        shutil.copyfile(args.config, out / "config_snapshot.yaml")
    run_meta = {
        "task_suite": args.task_suite,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _file_digest(args.checkpoint),
        "config": str(args.config),
        "seed": args.seed,
        "fixed_task_id": fixed,
        "num_trials": args.num_trials,
        "num_workers": args.num_workers,
        "max_tasks": args.max_tasks,
        "max_steps": args.max_steps,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }

    num_workers, items = _build_work_items(task_count, args.num_trials, args.num_workers)
    initargs = (args.config, args.checkpoint, args.task_suite, str(out),
                args.max_steps, args.seed, fixed)
    context = mp.get_context("spawn")
    results, failed = [], []
    pool = context.Pool(
        processes=num_workers,
        initializer=_initialize_worker,
        initargs=initargs,
    )
    try:
        pending = [pool.apply_async(_evaluate_task, (it,)) for it in items]
        for job in pending:
            try:
                results.append(job.get())
            except Exception as exc:
                failed.append(repr(exc))
                print("FAILED", exc, flush=True)
    finally:
        pool.close()
        pool.join()

    # Write per-episode records (jsonl), sorted by (task_index, episode_index).
    records = [r for res in results for r in res["records"]]
    records.sort(key=lambda r: (r["task_index"], r["episode_index"]))
    with open(out / "episode_results.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = _summarize(task_count, args.num_trials, records, failed, fixed)
    summary.update({
        "task_suite": args.task_suite,
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
    })
    with open(out / "success_rates.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    run_meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
    run_meta["total_episodes"] = summary["total_episodes"]
    run_meta["total_successes"] = summary["total_successes"]
    with open(out / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, ensure_ascii=False, indent=2)

    print(f"DONE {args.task_suite}: {summary['total_successes']}/"
          f"{summary['total_episodes']} = {summary['success_rate']*100:.2f}% "
          f"(complete={summary['complete']})", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
