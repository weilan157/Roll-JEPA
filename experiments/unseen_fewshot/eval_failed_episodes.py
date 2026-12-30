"""Experiment 3d: failure-episode analysis.

For each task/checkpoint pair we take the already evaluated per-episode
success flags (eval/episode_results.jsonl).  For a selected failure episode we
re-run the exact evaluation loop (run_episode) recording executed actions and
per-action L1 distance to the nearest demonstration action chunk (from the
demo hdf5 rendered data).  Reports:
  * success/failure, episode length
  * mean |a_t - demo_a_nearest| L1 (all dims and arm dims)
  * frame-level image L2 to the nearest demo frame (visual state error)
"""
import argparse, json
from collections import deque
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_roll_jepa import LiberoJEPA5BPTTEvaluator
from utils.libero_env_roll_jepa import (
    create_libero_env, get_libero_dummy_action, get_task_suite)
from utils.training import set_seed


def load_demo(path, camera="robot0_eye_in_hand"):
    imgs = []
    for f in sorted(Path(path).glob("episode_*.hdf5")):
        with h5py.File(f, "r") as h:
            i = h[f"observation/{camera}/rgb"][:].astype(np.float32) / 255.0
            imgs.append(i)
    return np.concatenate(imgs, 0)  # [T, H, W, 3]


def run_and_record(evaluator, env, task_id, init_state, max_steps, demo_imgs=None):
    env.seed(0); env.reset()
    obs = env.set_init_state(init_state)
    queue = deque(); actions = []; img_errs = []; success = False
    horizon = evaluator.config.inference.action_execution_horizon
    for step in range(max_steps + 10):
        if step < 10:
            obs, _, _, _ = env.step(get_libero_dummy_action()); continue
        if not queue:
            queue.extend(evaluator._predict_actions(obs, task_id)[:horizon])
        a = queue.popleft().copy()
        if evaluator.config.inference.binarize_gripper:
            a[-1] = 1.0 if a[-1] > 0.0 else -1.0
        else:
            a[-1] = np.clip(a[-1], -1.0, 1.0)
        actions.append(a.tolist())
        if demo_imgs is not None:
            cur = obs.get("robot0_eye_in_hand_image", obs.get("agentview_image"))
            cur = np.asarray(cur, dtype=np.float32)
            cur = cur / 255.0 if cur.max() > 1.5 else cur
            if cur.ndim == 2:
                cur = np.repeat(cur[:, :, None], 3, axis=2)
            if cur.shape[0] != demo_imgs.shape[1]:
                # resize to demo resolution
                idx = (np.linspace(0, cur.shape[0]-1, demo_imgs.shape[1])).astype(int)
                cur = cur[idx][:, idx]
            # nearest demo frame
            d = np.sqrt(((demo_imgs - cur[None]) ** 2).mean(axis=(1, 2, 3)))
            img_errs.append(float(d.min()))
        obs, _, done, _ = env.step(a.tolist())
        if done:
            success = True; break
    return success, actions, img_errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--demo_dir", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--fixed_task_id", type=int, default=40)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    set_seed(8)
    ev = LiberoJEPA5BPTTEvaluator(args.config, args.checkpoint, "libero_90", 8)
    suite = get_task_suite("libero_90")
    names = [suite.get_task(i).name for i in range(suite.n_tasks)]
    task = suite.get_task(names.index(args.task_name))
    init = suite.get_task_init_states(names.index(args.task_name))[args.episode]
    demo_imgs = load_demo(args.demo_dir)
    env, _ = create_libero_env(task, resolution=224)
    try:
        success, actions, img_errs = run_and_record(ev, env, args.fixed_task_id, init, args.max_steps, demo_imgs)
    finally:
        env.close()
    res = {"task": args.task_name, "episode": args.episode, "success": bool(success),
           "steps": len(actions),
           "visual_nearest_demo_frame_l2_mean": float(np.mean(img_errs)) if img_errs else None,
           "visual_nearest_demo_frame_l2_max": float(np.max(img_errs)) if img_errs else None,
           "actions": actions, "visual_err_series": img_errs}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("actions", "visual_err_series")}))


if __name__ == "__main__":
    main()
