"""Evaluate a trained Roll-JEPA checkpoint on UNSEEN LIBERO tasks.

The base policy was trained on the 40 tasks of libero_goal/spatial/object/10.
``libero_90`` contains 90 completely unseen tasks (none of them are in the
training set).  This script re-uses the repository evaluator but does NOT
modify any existing training/evaluation file.

What it does:
  * loads the evaluation task suite, by default ``libero_90``;
  * forces the model's task_id to a fixed value (default 0), because unseen
    tasks have no task embedding in the trained 40-task table;
  * re-uses eval_parallel_roll_jepa's parallel worker pool.

Typical usage:
    python experiments/unseen_task_eval/eval_unseen.py \\
      --config checkpoints/roll_jepa_40tasks/config_roll_jepa.yaml \\
      --checkpoint checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt \\
      --task_suite libero_90 --num_trials 10 --num_workers 4 --seed 8
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.training import set_seed, validate_proprio_mode
from eval_roll_jepa import MAX_STEPS, LiberoJEPA5BPTTEvaluator
from utils.libero_env_roll_jepa import create_libero_env, get_task_suite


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
                       property_dir, max_steps, seed, fixed_task_id):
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
    task_index, episode_start, episode_end = work_item
    ev = _WORKER_EVALUATOR
    task = ev.task_suite.get_task(task_index)
    env, task_description = create_libero_env(
        task, resolution=ev.config.inference.get(
            "render_resolution", ev.config.dataset.image_size[0])
    )
    initial_states = ev.task_suite.get_task_init_states(task_index)
    max_steps = _WORKER_MAX_STEPS or 500
    successes = 0
    try:
        for episode in range(episode_start, episode_end):
            set_seed(_WORKER_SEED + task_index * 100_000 + episode)
            # use a fixed task_id for unseen tasks: there is no embedding for them
            success, _ = ev.run_episode(
                env, _WORKER_FIXED_TASK_ID, initial_states[episode], max_steps,
                save_video=False,
            )
            successes += int(success)
    finally:
        env.close()
    return {
        "task_index": task_index, "task_name": task.name,
        "task_description": task_description,
        "episode_start": episode_start, "episode_end": episode_end,
        "successes": successes, "episodes": episode_end - episode_start,
        "success_rate": successes / (episode_end - episode_start),
    }


def _worker(work_item, initargs, conn):
    try:
        _initialize_worker(*initargs)
        conn.send({"status": "completed", "result": _evaluate_task(work_item)})
    except Exception:
        import traceback
        conn.send({"status": "error", "traceback": traceback.format_exc()})
    finally:
        conn.close()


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

    cfg = OmegaConf.load(args.config)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validate_proprio_mode(cfg, ck)
    task_names = list(ck["task_names"])
    fixed = args.fixed_task_id % len(task_names)
    del ck

    suite = get_task_suite(args.task_suite)
    task_count = suite.n_tasks if args.max_tasks <= 0 else min(args.max_tasks, suite.n_tasks)
    out = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "experiments/unseen_task_eval/results" / args.task_suite)
    out.mkdir(parents=True, exist_ok=True)
    num_workers, items = _build_work_items(task_count, args.num_trials, args.num_workers)

    initargs = (args.config, args.checkpoint, args.task_suite, str(out),
                None, args.max_steps, args.seed, fixed)
    context = mp.get_context("spawn")
    results, failed = [], []
    # A Pool with initializer so each worker sets up its evaluator once.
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

    merged = {}
    for r in results:
        key = r["task_index"]
        t = merged.setdefault(key, {
            "task_index": key, "task_name": r["task_name"],
            "task_description": r["task_description"],
            "successes": 0, "episodes": 0})
        t["successes"] += r["successes"]
        t["episodes"] += r["episodes"]
    task_list = sorted(merged.values(), key=lambda x: x["task_index"])
    for t in task_list:
        t["success_rate"] = t["successes"] / t["episodes"]
    total_s = sum(t["successes"] for t in task_list)
    total_e = sum(t["episodes"] for t in task_list)
    summary = {
        "task_suite": args.task_suite, "checkpoint": args.checkpoint,
        "fixed_task_id": fixed, "num_workers": num_workers,
        "total_successes": total_s, "total_episodes": total_e,
        "success_rate": total_s / max(total_e, 1),
        "complete": len(task_list) == task_count,
        "failed_jobs": failed,
        "tasks": {t["task_name"]: t for t in task_list},
    }
    with open(out / "success_rates.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"DONE {args.task_suite}: {total_s}/{total_e} = "
          f"{summary['success_rate']*100:.2f}%  (complete={summary['complete']})", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
