"""Closed-loop LIBERO evaluation for the architecture experiments.

Supports token cross-attention (TCA), multi-view / temporal policies,
flow-matching + value reranking, and the existing wrist-only fusion
checkpoints through one unified policy interface:

    policy.camera_names  - tuple of camera names (wrist first)
    policy.history_len   - number of frames kept per camera (oldest -> newest)
    policy.predict_action(pixel_values, state, conditions) -> normalized actions
    policy.denormalize_action(actions)

``pixel_values`` has shape [B, history_len, num_cameras, 3, H, W] (uint8).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.fusion_policy import QwenFusionPolicy  # noqa: E402
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.training import load_fusion_checkpoint  # noqa: E402
from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8  # noqa: E402
from utils.libero_env_roll_jepa import (  # noqa: E402
    SIM_CAMERA_KEYS,
    create_libero_env,
    get_libero_dummy_action,
    get_libero_proprio,
    get_task_suite,
)
from utils.training import set_seed  # noqa: E402


class _BaselineWristPolicy(torch.nn.Module):
    """Unified wrapper around the existing QwenFusionPolicy."""

    camera_names = ("robot0_eye_in_hand",)
    history_len = 1

    def __init__(self, policy: QwenFusionPolicy):
        super().__init__()
        self.policy = policy

    def predict_action(self, pixel_values, state, conditions):
        if pixel_values.ndim == 6:
            pixel_values = pixel_values[:, -1]
        elif pixel_values.ndim == 5:
            pass
        else:
            raise ValueError(f"unexpected pixel_values shape {tuple(pixel_values.shape)}")
        return self.policy.predict_action(pixel_values, state, conditions)

    def denormalize_action(self, actions):
        return self.policy.denormalize_action(actions)


def load_policy(checkpoint: Path, *, device: torch.device, labels_path: Path,
                flow_samples: int | None = None, flow_steps: int | None = None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    fmt = payload.get("format")
    metadata = payload.get("metadata", {})
    if fmt == "roll_jepa_tca":
        from experiments.qwen35_fusion.arch.token_policy import load_tca_checkpoint

        config, policy, metadata = load_tca_checkpoint(checkpoint, device="cpu")
    elif fmt == "roll_jepa_multiview":
        from experiments.qwen35_fusion.arch.multiview_policy import load_multiview_checkpoint

        config, policy, _, metadata = load_multiview_checkpoint(checkpoint, device="cpu")
    elif fmt == "roll_jepa_flowvq":
        from experiments.qwen35_fusion.arch.flow_value import load_flow_checkpoint

        config, policy, metadata = load_flow_checkpoint(checkpoint, device="cpu")
        if flow_samples is not None:
            policy.num_samples = int(flow_samples)
            if int(flow_samples) > 1 and getattr(policy, "value_expert", None) is not None:
                policy.selection = "q"
        if flow_steps is not None:
            policy.flow_steps = int(flow_steps)
    elif fmt == "roll_jepa_adapter_centric":
        from experiments.qwen35_fusion.arch.adapter_centric import (
            load_adapter_centric_checkpoint,
        )

        config, policy, _, metadata = load_adapter_centric_checkpoint(
            checkpoint, device="cpu"
        )
    elif fmt == "roll_jepa_qwen35_fusion":
        config, model, encoder, labels, payload = load_fusion_checkpoint(
            checkpoint, map_location="cpu"
        )
        policy = _BaselineWristPolicy(QwenFusionPolicy(model, encoder))
        metadata = payload.get("metadata", {})
    else:
        raise SystemExit(f"Unsupported checkpoint format: {fmt!r}")

    if isinstance(policy, torch.nn.Module):
        policy = policy.to(device)
    policy.eval() if hasattr(policy, "eval") else None
    return config, policy, metadata


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def _history_tensor(
    history: deque, camera_names, image_size, device, expected_history_len: int = 1
) -> torch.Tensor:
    """Build [1, history_len, num_cameras, 3, H, W] uint8 from obs history."""
    frames = list(history)
    if len(frames) == 0:
        raise ValueError("empty observation history")
    while len(frames) < expected_history_len:
        frames.insert(0, frames[0])
    frames = frames[-expected_history_len:]
    per_camera = []
    for camera in camera_names:
        camera_frames = []
        for obs in frames:
            rgb = prepare_libero_rgb_uint8(
                obs[SIM_CAMERA_KEYS[camera]], camera, image_size, rotate=True
            )
            camera_frames.append(rgb)
        per_camera.append(np.stack(camera_frames, axis=0))  # [T,3,H,W]
    # [T, C, 3, H, W]
    stacked = np.stack(per_camera, axis=1)
    return torch.from_numpy(stacked).unsqueeze(0).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--task_names", nargs="+", required=True)
    parser.add_argument("--suite", default="libero_90")
    parser.add_argument("--num_trials", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--execution_horizon", type=int, default=None)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--flow_samples", type=int, default=None)
    parser.add_argument("--flow_steps", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    labels = load_condition_labels(args.labels)
    config, policy, metadata = load_policy(
        args.checkpoint,
        device=device,
        labels_path=args.labels,
        flow_samples=args.flow_samples,
        flow_steps=args.flow_steps,
    )
    camera_names = tuple(getattr(policy, "camera_names", ("robot0_eye_in_hand",)))
    history_len = int(getattr(policy, "history_len", 1))
    print(f"arch checkpoint={args.checkpoint} cameras={camera_names} history={history_len}",
          flush=True)

    suite = get_task_suite(args.suite)
    suite_tasks = {suite.get_task(i).name: i for i in range(suite.n_tasks)}
    for name in args.task_names:
        if name not in suite_tasks:
            raise SystemExit(f"Task not in {args.suite}: {name}")
        if name not in labels:
            raise SystemExit(f"No label for task: {name}")

    image_size = tuple(config.dataset.image_size)
    resolution = int(config.inference.get("render_resolution", image_size[0]))
    execution_horizon = int(
        args.execution_horizon
        if args.execution_horizon is not None
        else config.inference.get("action_execution_horizon", 9)
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    plan_latencies: list[float] = []
    started_clock = time.perf_counter()
    print(
        f"mode=arch_eval device={device} horizon={execution_horizon} "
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
                    history = deque(maxlen=history_len)
                    history.append(obs)
                    action_queue: deque = deque()
                    episode_plan_latencies: list[float] = []
                    executed_steps = 0
                    success = False
                    for step in range(args.max_steps + args.warmup_steps):
                        if step < args.warmup_steps:
                            obs, _, _, _ = env.step(get_libero_dummy_action())
                            history.append(obs)
                            continue
                        if not action_queue:
                            plan_started = time.perf_counter()
                            pixel_values = _history_tensor(
                                history, camera_names, image_size, device, history_len
                            )
                            state = None
                            if config.model.get("use_proprio", True):
                                state = torch.from_numpy(get_libero_proprio(obs)).reshape(1, -1).to(device)
                            with torch.inference_mode(), torch.amp.autocast(
                                "cuda", dtype=torch.bfloat16, enabled=use_bf16
                            ):
                                prediction = policy.predict_action(
                                    pixel_values, state, [condition]
                                )
                            actions = policy.denormalize_action(prediction)[0].float().cpu().numpy()
                            if not np.isfinite(actions).all():
                                raise RuntimeError("policy produced non-finite actions")
                            latency_ms = (time.perf_counter() - plan_started) * 1000.0
                            episode_plan_latencies.append(latency_ms)
                            plan_latencies.append(latency_ms)
                            action_queue.extend(actions[:execution_horizon])
                        action = action_queue.popleft().copy()
                        action[-1] = np.clip(action[-1], -1.0, 1.0)
                        obs, _, done, _ = env.step(action.tolist())
                        history.append(obs)
                        executed_steps += 1
                        if done:
                            success = True
                            break
                    task_successes += int(success)
                    episode_file.write(json.dumps({
                        "task_name": task_name,
                        "episode": episode,
                        "success": bool(success),
                        "steps": executed_steps,
                        "plan_calls": len(episode_plan_latencies),
                        "plan_latency_ms_mean": (
                            float(np.mean(episode_plan_latencies))
                            if episode_plan_latencies else 0.0
                        ),
                    }) + "\n")
                    print(
                        f"{task_name} ep={episode}/{args.num_trials - 1} "
                        f"success={success} steps={executed_steps} "
                        f"plans={len(episode_plan_latencies)} "
                        f"plan_ms={np.mean(episode_plan_latencies) if episode_plan_latencies else 0:.2f}",
                        flush=True,
                    )
            finally:
                env.close()
            records.append({
                "task_name": task_name,
                "task_index": task_index,
                "task_description": task_description,
                "episodes": args.num_trials,
                "successes": task_successes,
                "success_rate": task_successes / max(args.num_trials, 1),
            })
            print(f"TASK {task_name}: {task_successes}/{args.num_trials}", flush=True)

    total_successes = sum(record["successes"] for record in records)
    total_episodes = sum(record["episodes"] for record in records)
    summary = {
        "suite": args.suite,
        "mode": "arch_eval",
        "arch_metadata": {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool, type(None)))},
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "num_trials_per_task": args.num_trials,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "execution_horizon": execution_horizon,
        "task_count": len(records),
        "total_successes": total_successes,
        "total_episodes": total_episodes,
        "success_rate": total_successes / max(total_episodes, 1),
        "complete": True,
        "plan_calls": len(plan_latencies),
        "plan_latency_ms_mean": float(np.mean(plan_latencies)) if plan_latencies else 0.0,
        "plan_latency_ms_p95": _percentile(plan_latencies, 0.95),
        "elapsed_seconds": time.perf_counter() - started_clock,
        "tasks": {record["task_name"]: record for record in records},
    }
    (output_dir / "success_rates.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"DONE {args.suite} arch: {total_successes}/{total_episodes} = "
        f"{summary['success_rate'] * 100:.2f}% (complete=True)",
        flush=True,
    )


if __name__ == "__main__":
    main()
