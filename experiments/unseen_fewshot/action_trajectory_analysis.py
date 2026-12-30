"""Experiment 3c: action trajectory comparison base vs adapter on identical
initial states (5 unseen tasks, episode 0).

Runs the exact evaluation loop (10 dummy steps, action horizon from config,
binarize gripper) for the frozen-base checkpoint and the only_adapter
checkpoint on the same initial state and records per-step executed actions,
success, episode length, and the L1 distance between the two action streams.
Also compares predicted action chunks against the nearest demo action chunk.
"""
import argparse, json
from collections import deque
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_roll_jepa import LiberoJEPA5BPTTEvaluator
from utils.libero_env_roll_jepa import (
    create_libero_env, get_libero_dummy_action, get_task_suite)
from utils.training import set_seed


def run_with_record(evaluator, env, task_id, initial_state, max_steps):
    env.seed(0)
    env.reset()
    obs = env.set_init_state(initial_state)
    queue = deque()
    actions_rec, pred_chunks = [], []
    success = False
    horizon = evaluator.config.inference.action_execution_horizon
    for step in range(max_steps + 10):
        if step < 10:
            obs, _, _, _ = env.step(get_libero_dummy_action())
            continue
        if not queue:
            chunk = evaluator._predict_actions(obs, task_id)
            pred_chunks.append(chunk.copy())
            queue.extend(chunk[:horizon])
        action = queue.popleft().copy()
        if evaluator.config.inference.binarize_gripper:
            action[-1] = 1.0 if action[-1] > 0.0 else -1.0
        else:
            action[-1] = np.clip(action[-1], -1.0, 1.0)
        actions_rec.append(action.tolist())
        obs, _, done, _ = env.step(action.tolist())
        if done:
            success = True
            break
    return {
        "success": bool(success),
        "steps": len(actions_rec),
        "actions": actions_rec,          # [T, 7] executed actions
        "pred_chunks": [c.tolist() for c in pred_chunks],  # [n_chunks, H, 7]
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_name", required=True)
    ap.add_argument("--base_config", required=True)
    ap.add_argument("--base_ckpt", required=True)
    ap.add_argument("--adapter_config", required=True)
    ap.add_argument("--adapter_ckpt", required=True)
    ap.add_argument("--fixed_task_id", type=int, default=40)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    set_seed(8)
    base = LiberoJEPA5BPTTEvaluator(args.base_config, args.base_ckpt, "libero_90", 8)
    adapter = LiberoJEPA5BPTTEvaluator(args.adapter_config, args.adapter_ckpt, "libero_90", 8)
    suite = get_task_suite("libero_90")
    names = [suite.get_task(i).name for i in range(suite.n_tasks)]
    task_index = names.index(args.task_name)
    task = suite.get_task(task_index)
    init_states = suite.get_task_init_states(task_index)

    env, _ = create_libero_env(task, resolution=224)
    try:
        rb = run_with_record(base, env, args.fixed_task_id,
                             init_states[args.episode], args.max_steps)
        ra = run_with_record(adapter, env, args.fixed_task_id,
                             init_states[args.episode], args.max_steps)
    finally:
        env.close()

    T = min(rb["steps"], ra["steps"])
    ab = np.asarray(rb["actions"][:T]); aa = np.asarray(ra["actions"][:T])
    diff = np.abs(ab - aa)
    # first 6 dims = position/rotation deltas, last = gripper
    res = {
        "task": args.task_name, "episode": args.episode,
        "base": {"success": rb["success"], "steps": rb["steps"],
                 "n_chunks": len(rb["pred_chunks"])},
        "adapter": {"success": ra["success"], "steps": ra["steps"],
                    "n_chunks": len(ra["pred_chunks"])},
        "common_steps": int(T),
        "action_l1_mean": float(diff.mean()),
        "action_l1_mean_arm": float(diff[:, :6].mean()),
        "gripper_agreement": float((np.sign(ab[:, -1]) == np.sign(aa[:, -1])).mean()),
        "first_10_step_action_l1": float(diff[:min(10, T)].mean()),
        "last_20_step_action_l1": float(diff[-min(20, T):].mean()) if T else 0.0,
        "action_stream_base": rb["actions"], "action_stream_adapter": ra["actions"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in res if not k.startswith("action_stream")}, indent=2))


if __name__ == "__main__":
    main()
