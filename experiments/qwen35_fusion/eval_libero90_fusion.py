"""Closed-loop LIBERO-90 evaluation for Qwen-structured-condition policies.

Two modes share one loop:
  * ``--interface`` given: a base Roll-JEPA checkpoint plus an interface
    checkpoint (zero-shot conditioning on unseen task labels);
  * otherwise: a full fusion checkpoint saved by action-supervised fine-tuning.

LIBERO's Python environment must be active and LIBERO_HOME/LIBERO_CONFIG_PATH
set. On this WSL host use MUJOCO_GL=osmesa because /dev/dri is not accessible.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.fusion_policy import QwenFusionPolicy  # noqa: E402
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.model_io import file_sha256, load_base_model  # noqa: E402
from experiments.qwen35_fusion.training import (  # noqa: E402
    load_fusion_checkpoint,
    load_interface_checkpoint,
)
from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8  # noqa: E402
from utils.libero_env_roll_jepa import (  # noqa: E402
    SIM_CAMERA_KEYS,
    create_libero_env,
    get_libero_dummy_action,
    get_libero_proprio,
    get_task_suite,
)
from utils.training import set_seed  # noqa: E402


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def _load_policy(args, device: torch.device):
    labels = {}
    if args.interface:
        config_path = args.config or str(
            PROJECT_ROOT / "experiments/qwen35_fusion/roll_jepa_epoch45.yaml"
        )
        config, model, _ = load_base_model(
            config_path,
            args.checkpoint,
            device="cpu",
            norm_stats_path=args.norm_stats_path,
        )
        encoder, _ = load_interface_checkpoint(args.interface, map_location="cpu")
        if args.labels:
            labels = load_condition_labels(args.labels)
        source_kind = "base_plus_interface"
    else:
        config, model, encoder, labels, _ = load_fusion_checkpoint(
            args.checkpoint, map_location="cpu", norm_stats_path=args.norm_stats_path
        )
        if args.labels:
            labels.update(load_condition_labels(args.labels))
        source_kind = "fusion_checkpoint"
    if encoder.embed_dim != model.embed_dim:
        raise SystemExit(
            f"Interface embed_dim={encoder.embed_dim} does not match "
            f"Roll-JEPA embed_dim={model.embed_dim}"
        )
    policy = QwenFusionPolicy(model, encoder).to(device).eval()
    return config, model, policy, labels, source_kind


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="base Roll-JEPA checkpoint or a full fusion checkpoint")
    parser.add_argument("--interface", default=None,
                        help="interface checkpoint; selects zero-shot base+interface mode")
    parser.add_argument("--labels", default=None,
                        help="condition-label JSON; required in zero-shot mode")
    parser.add_argument("--config", default=None,
                        help="base config for zero-shot base+interface mode")
    parser.add_argument("--norm_stats_path", default=None)
    parser.add_argument(
        "--suite", default="libero_90",
        choices=["libero_90", "libero_goal", "libero_spatial",
                 "libero_object", "libero_10"],
        help="LIBERO suite containing --task_names",
    )
    parser.add_argument("--task_names", nargs="+", required=True,
                        help="exact task names from --suite (without _demo suffix)")
    parser.add_argument("--num_trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--execution_horizon", type=int, default=None)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.num_trials < 1 or args.max_steps < 1 or args.warmup_steps < 0:
        raise SystemExit("num_trials, max_steps must be positive; warmup_steps non-negative")
    if args.interface and not args.labels:
        raise SystemExit("--labels is required with --interface (zero-shot mode)")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    started = datetime.now(timezone.utc)
    config, model, policy, labels, source_kind = _load_policy(args, device)
    suite = get_task_suite(args.suite)
    suite_tasks = {
        suite.get_task(index).name: index for index in range(suite.n_tasks)
    }
    for name in args.task_names:
        if name not in suite_tasks:
            raise SystemExit(f"Task not in {args.suite}: {name}")
        if name not in labels:
            raise SystemExit(f"No structured condition label for task: {name}")
    if len(set(args.task_names)) != len(args.task_names):
        raise SystemExit("Duplicate --task_names entries are not allowed")

    image_size = tuple(config.dataset.image_size)
    camera_names = tuple(config.dataset.camera_names)
    resolution = int(
        config.inference.get("render_resolution", config.dataset.image_size[0])
    )
    execution_horizon = int(
        args.execution_horizon
        if args.execution_horizon is not None
        else config.inference.get("action_execution_horizon", 9)
    )
    if not 1 <= execution_horizon <= model.action_chunk_size:
        raise SystemExit(
            f"execution_horizon must be in [1, {model.action_chunk_size}]"
        )
    binarize_gripper = bool(config.inference.get("binarize_gripper", False))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def observation_to_batch(obs):
        images = np.stack([
            prepare_libero_rgb_uint8(
                obs[SIM_CAMERA_KEYS[camera]], camera, image_size, rotate=True
            )
            for camera in camera_names
        ])
        pixel_values = torch.from_numpy(images).unsqueeze(0).to(device)
        state = None
        if model.use_proprio:
            state = torch.from_numpy(get_libero_proprio(obs)).reshape(1, -1).to(device)
        return pixel_values, state

    def predict_actions(obs, condition):
        pixel_values, state = observation_to_batch(obs)
        with torch.inference_mode(), torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=use_bf16
        ):
            prediction = policy.predict_action(pixel_values, state, [condition])
        actions = policy.denormalize_action(prediction)[0].float().cpu().numpy()
        if not np.isfinite(actions).all():
            raise RuntimeError("Policy produced non-finite actions")
        return actions

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    plan_latencies = []
    started_clock = time.perf_counter()
    print(
        f"mode={source_kind} device={device} horizon={execution_horizon} "
        f"trials={args.num_trials} tasks={len(args.task_names)}",
        flush=True,
    )
    episode_path = output_dir / "episode_results.jsonl"
    with open(episode_path, "w", encoding="utf-8") as episode_file:
        for task_name in args.task_names:
            task_index = suite_tasks[task_name]
            task = suite.get_task(task_index)
            condition = labels[task_name]
            initial_states = suite.get_task_init_states(task_index)
            env, task_description = create_libero_env(task, resolution=resolution)
            task_successes = 0
            try:
                for episode in range(args.num_trials):
                    set_seed(args.seed + task_index * 100_000 + episode)
                    env.seed(0)
                    env.reset()
                    obs = env.set_init_state(initial_states[episode])
                    action_queue: deque = deque()
                    episode_plan_latencies: list[float] = []
                    executed_steps = 0
                    success = False
                    for step in range(args.max_steps + args.warmup_steps):
                        if step < args.warmup_steps:
                            obs, _, _, _ = env.step(get_libero_dummy_action())
                            continue
                        if not action_queue:
                            plan_started = time.perf_counter()
                            actions = predict_actions(obs, condition)
                            latency_ms = (time.perf_counter() - plan_started) * 1000.0
                            episode_plan_latencies.append(latency_ms)
                            plan_latencies.append(latency_ms)
                            action_queue.extend(actions[:execution_horizon])
                        action = action_queue.popleft().copy()
                        if binarize_gripper:
                            action[-1] = 1.0 if action[-1] > 0.0 else -1.0
                        else:
                            action[-1] = np.clip(action[-1], -1.0, 1.0)
                        obs, _, done, _ = env.step(action.tolist())
                        executed_steps += 1
                        if done:
                            success = True
                            break
                    record = {
                        "task_index": task_index,
                        "task_name": task_name,
                        "task_description": task_description,
                        "episode_index": episode,
                        "initial_state_index": episode,
                        "seed": args.seed + task_index * 100_000 + episode,
                        "success": bool(success),
                        "executed_steps": executed_steps,
                        "plan_calls": len(episode_plan_latencies),
                        "plan_latency_ms_mean": (
                            float(np.mean(episode_plan_latencies))
                            if episode_plan_latencies else 0.0
                        ),
                        "condition": condition.to_dict(),
                    }
                    records.append(record)
                    episode_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    episode_file.flush()
                    task_successes += int(success)
                    print(
                        f"{task_name} ep={episode}/{args.num_trials - 1} "
                        f"success={success} steps={executed_steps} "
                        f"plans={len(episode_plan_latencies)} "
                        f"plan_ms={record['plan_latency_ms_mean']:.2f}",
                        flush=True,
                    )
            finally:
                env.close()
            print(f"TASK {task_name}: {task_successes}/{args.num_trials}", flush=True)

    tasks_summary = {}
    for name in args.task_names:
        task_records = [record for record in records if record["task_name"] == name]
        successes = sum(record["success"] for record in task_records)
        tasks_summary[name] = {
            "task_index": suite_tasks[name],
            "task_description": task_records[0]["task_description"] if task_records else None,
            "episodes": len(task_records),
            "successes": successes,
            "success_rate": successes / max(len(task_records), 1),
        }
    total_successes = sum(record["success"] for record in records)
    total_episodes = len(records)
    summary = {
        "suite": args.suite,
        "mode": source_kind,
        "checkpoint": str(args.checkpoint),
        "interface": str(args.interface) if args.interface else None,
        "labels": str(args.labels) if args.labels else None,
        "seed": args.seed,
        "num_trials_per_task": args.num_trials,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "execution_horizon": execution_horizon,
        "task_count": len(args.task_names),
        "total_successes": int(total_successes),
        "total_episodes": total_episodes,
        "success_rate": total_successes / max(total_episodes, 1),
        "complete": total_episodes == len(args.task_names) * args.num_trials,
        "plan_calls": len(plan_latencies),
        "plan_latency_ms_mean": float(np.mean(plan_latencies)) if plan_latencies else 0.0,
        "plan_latency_ms_p95": _percentile(plan_latencies, 0.95),
        "tasks": tasks_summary,
    }
    (output_dir / "success_rates.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    finished = datetime.now(timezone.utc)
    run_meta = {
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "wall_seconds": time.perf_counter() - started_clock,
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "interface_sha256": file_sha256(args.interface) if args.interface else None,
        "labels_sha256": file_sha256(args.labels) if args.labels else None,
        "device": str(device),
        "use_bf16": use_bf16,
        "args": vars(args),
    }
    (output_dir / "run_meta.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"DONE {args.suite} {source_kind}: {int(total_successes)}/{total_episodes} = "
        f"{total_successes / max(total_episodes, 1) * 100:.2f}% "
        f"(complete={summary['complete']})",
        flush=True,
    )
    print("saved:", output_dir, flush=True)


if __name__ == "__main__":
    main()
