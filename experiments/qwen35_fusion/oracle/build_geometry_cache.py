"""Cache source-task GT geometry, frozen base actions and target actions for D2.

Run with the LIBERO venv because simulator replay is used.  The resulting
cache is consumed by ``train_geometry_adapter.py`` (training) and is never
needed by D0/D1.  Only the 40 source tasks are used; no target demo is read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.adapter_centric import (  # noqa: E402
    load_adapter_centric_checkpoint,
)
from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    CHECKPOINT_ROOT,
    LABELS_TRAIN,
    RENDERED_TRAIN_ROOT,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.oracle.geometry import (  # noqa: E402
    geometry_vector,
    goal_spec,
)
from utils.libero_env_roll_jepa import (  # noqa: E402
    create_libero_env,
    get_task_suite,
)

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
DEFAULT_BASE = CHECKPOINT_ROOT / "adapter_centric/zeroshot_lowrank_low/fusion_ac.pt"


def _episode_files(root: Path, task_name: str) -> list[Path]:
    suffix = root / task_name
    if not suffix.is_dir():
        return []
    return sorted(suffix.glob("demo_clean/data/*.hdf5"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "experiments/qwen35_fusion/runs/oracle/cache/geometry_source_lowrank.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    labels = load_condition_labels(LABELS_TRAIN)
    config, policy, _, _ = load_adapter_centric_checkpoint(args.base_checkpoint, device=device)
    policy.eval()
    base_model = policy.base_model
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    task_suites = {}
    for suite_name in SUITES:
        suite = get_task_suite(suite_name)
        for i in range(suite.n_tasks):
            task_suites[suite.get_task(i).name] = (suite_name, suite, i)

    cache_tasks = []
    all_geom, all_base, all_target, all_mask = [], [], [], []
    all_task_index = []
    system_seed = 8
    torch.manual_seed(system_seed)
    started = time.perf_counter()

    for task_name, (suite_name, suite, task_index) in task_suites.items():
        if task_name not in labels:
            continue
        files = _episode_files(RENDERED_TRAIN_ROOT / f"{suite_name}_hdf5_224", task_name)
        if not files:
            continue
        task = suite.get_task(task_index)
        env, _ = create_libero_env(task, resolution=224)
        try:
            env.seed(0)
            env.reset()
            spec = goal_spec(env)
            if (
                not spec["movable_objects"]
                or spec["primary_object"] is None
                or spec["target_body"] is None
                or spec["multi_object"]
            ):
                print(f"SKIP {task_name} primary={spec['primary_object']} target={spec['target_body']} multi={spec['multi_object']}", flush=True)
                continue
            condition = labels[task_name]
            condition_emb = policy.encode_conditions([condition], device=device).detach().cpu()
            task_geom, task_base, task_target, task_mask = [], [], [], []
            for path in files:
                with h5py.File(path, "r") as f:
                    rgb = np.asarray(f["observation/robot0_eye_in_hand/rgb"])
                    states = np.asarray(f["states"])
                    actions = np.asarray(f["action"], dtype=np.float32)
                    gripper = np.asarray(f["gripper_qpos"], dtype=np.float32)
                    proprio = np.asarray(f["proprio"], dtype=np.float32)
                length = int(actions.shape[0])
                if length < 2:
                    continue
                geom = []
                for t in range(length):
                    env.env.sim.set_state_from_flattened(states[t])
                    env.env.sim.forward()
                    geom.append(geometry_vector(env, spec, gripper[t]))
                target_raw = np.zeros((length, 16, 7), dtype=np.float32)
                target_mask = np.zeros((length, 16), dtype=np.bool_)
                for t in range(length):
                    end = min(length, t + 16)
                    n = end - t
                    target_raw[t, :n] = actions[t:end]
                    target_mask[t, :n] = True
                with torch.inference_mode():
                    target = base_model.normalize_action(
                        torch.from_numpy(target_raw).to(device)
                    ).reshape(length, 112).detach().cpu()
                    base_actions = np.zeros((length, 112), dtype=np.float32)
                    images = torch.from_numpy(
                        np.transpose(rgb, (0, 3, 1, 2))
                    ).unsqueeze(1)  # [T,1,3,H,W]
                    states_t = torch.from_numpy(proprio[:, :7].astype(np.float32))
                    for start in range(0, length, 32):
                        end = min(length, start + 32)
                        pixel = images[start:end].to(device)
                        state = states_t[start:end].to(device)
                        conditions = [condition] * (end - start)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            action = policy.predict_action(pixel, state, conditions)
                        base_actions[start:end] = action.float().reshape(end - start, 112).cpu().numpy()
                task_geom.append(torch.from_numpy(np.asarray(geom, dtype=np.float32)))
                task_base.append(torch.from_numpy(base_actions))
                task_target.append(target)
                task_mask.append(torch.from_numpy(target_mask))
            if not task_geom:
                continue
            task_id = len(cache_tasks)
            cache_tasks.append({
                "task_id": task_id,
                "task_name": task_name,
                "suite": suite_name,
                "primary_object": spec["primary_object"],
                "target_body": spec["target_body"],
                "fixture_body": spec["fixture_body"],
                "condition_embedding": condition_emb,
                "demos": len(task_geom),
                "frames": int(sum(g.shape[0] for g in task_geom)),
            })
            all_geom.append(torch.cat(task_geom, dim=0))
            all_base.append(torch.cat(task_base, dim=0))
            all_target.append(torch.cat(task_target, dim=0))
            all_mask.append(torch.cat(task_mask, dim=0))
            all_task_index.append(torch.full((sum(g.shape[0] for g in task_geom),), task_id, dtype=torch.long))
            print(
                f"CACHED {task_name} demos={len(task_geom)} frames={cache_tasks[-1]['frames']} "
                f"primary={spec['primary_object']} target={spec['target_body']}",
                flush=True,
            )
            if args.max_tasks and len(cache_tasks) >= args.max_tasks:
                break
        finally:
            env.close()

    payload = {
        "format": "roll_jepa_oracle_geometry_cache",
        "version": 1,
        "base_checkpoint": str(args.base_checkpoint),
        "tasks": cache_tasks,
        "geometry": torch.cat(all_geom, dim=0),
        "base_action": torch.cat(all_base, dim=0),
        "target_action": torch.cat(all_target, dim=0),
        "action_mask": torch.cat(all_mask, dim=0),
        "task_index": torch.cat(all_task_index, dim=0),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(
        f"Saved {args.output}: tasks={len(cache_tasks)} samples={payload['geometry'].shape[0]} "
        f"seconds={time.perf_counter()-started:.1f}",
        flush=True,
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(
            {
                "tasks": [
                    {k: v for k, v in task.items() if k != "condition_embedding"}
                    for task in cache_tasks
                ],
                "samples": int(payload["geometry"].shape[0]),
                "base_checkpoint": str(args.base_checkpoint),
                "seconds": time.perf_counter() - started,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n"
    )


if __name__ == "__main__":
    main()
