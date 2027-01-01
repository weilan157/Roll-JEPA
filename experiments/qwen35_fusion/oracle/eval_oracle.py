"""Closed-loop D0-D3 oracle diagnostics on the frozen blind suite.

D0: base policy + current v2 labels (no oracle)
D1: base policy + manually corrected oracle labels
D2: D1 + source-trained geometry residual adapter with GT object/goal geometry
D3: D2 + oracle phase (current-subtask condition and phase-specific geometry)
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

from experiments.qwen35_fusion.arch.adapter_centric import (  # noqa: E402
    load_adapter_centric_checkpoint,
)
from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    BASE_CHECKPOINT,
    CHECKPOINT_ROOT,
    RUNS_ROOT,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402
from experiments.qwen35_fusion.oracle.blind_suite import (  # noqa: E402
    ORACLE_LABELS_PATH,
    SUITE_PATH,
    load_suite,
    task_spec,
)
from experiments.qwen35_fusion.oracle.geometry import (  # noqa: E402
    geometry_vector,
    goal_spec,
    single_step_condition,
    step_bodies,
    update_phase,
)
from experiments.qwen35_fusion.oracle.geometry_policy import (  # noqa: E402
    load_geometry_adapter,
)
from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8  # noqa: E402
from utils.libero_env_roll_jepa import (  # noqa: E402
    create_libero_env,
    get_libero_dummy_action,
    get_libero_proprio,
    get_task_suite,
)
from utils.training import set_seed  # noqa: E402

DEFAULT_ZERO_SHOT_CHECKPOINT = (
    CHECKPOINT_ROOT / "adapter_centric/zeroshot_lowrank_low/fusion_ac.pt"
)
DEFAULT_GEOMETRY_CHECKPOINT = CHECKPOINT_ROOT / "oracle/geometry_lowrank/adapter.pt"
DEFAULT_V2_LABELS = RUNS_ROOT.parent / "libero90_qwen_labels_v2.json"
WRIST_CAMERA = "robot0_eye_in_hand"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(q * (len(ordered) - 1)))
    return float(ordered[index])


def _pixel_tensor(obs, image_size, device) -> torch.Tensor:
    rgb = prepare_libero_rgb_uint8(
        obs["robot0_eye_in_hand_image"], WRIST_CAMERA, image_size, rotate=True
    )
    return torch.from_numpy(rgb).unsqueeze(0).unsqueeze(0).to(device)


def _condition_for(condition_d0, condition_oracle, condition_mode, phase):
    if condition_mode == "D0":
        return condition_d0
    if condition_mode == "D3":
        return single_step_condition(condition_oracle, phase)
    return condition_oracle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--condition", choices=["D0", "D1", "D2", "D3"], required=True)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--execution-horizon", type=int, default=9)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--base-checkpoint", type=Path, default=DEFAULT_ZERO_SHOT_CHECKPOINT)
    parser.add_argument("--geometry-checkpoint", type=Path, default=DEFAULT_GEOMETRY_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", default="libero_90")
    args = parser.parse_args()

    entry = task_spec(args.task_id)
    task_name = entry["task_name"]
    suite = get_task_suite(args.suite)
    suite_tasks = {suite.get_task(i).name: i for i in range(suite.n_tasks)}
    if task_name not in suite_tasks:
        raise SystemExit(f"Task not in suite {args.suite}: {task_name}")
    task_index = suite_tasks[task_name]
    task = suite.get_task(task_index)
    initial_states = suite.get_task_init_states(task_index)

    labels_d0 = load_condition_labels(DEFAULT_V2_LABELS)
    labels_oracle = load_condition_labels(ORACLE_LABELS_PATH)
    condition_d0 = labels_d0[task_name]
    condition_oracle = labels_oracle[task_name]

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    config, policy, _, _ = load_adapter_centric_checkpoint(
        args.base_checkpoint, device=device
    )
    policy.eval()
    # The geometry adapter is trained with full-task condition embeddings, so
    # D3 must keep that embedding for the geometry branch even though the base
    # policy receives the single current-subtask condition.  Compute once.
    task_embedding_oracle = policy.encode_conditions(
        [condition_oracle], device=device
    ).float()
    adapter = None
    if args.condition in ("D2", "D3"):
        adapter, _ = load_geometry_adapter(args.geometry_checkpoint, device=device)
        adapter.eval()
        print(f"loaded geometry adapter: {args.geometry_checkpoint}", flush=True)
    image_size = tuple(config.dataset.image_size)
    resolution = int(config.inference.get("render_resolution", image_size[0]))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    env, task_description = create_libero_env(task, resolution=resolution)
    env.seed(0)
    env.reset()
    spec = goal_spec(env)
    print(
        f"condition={args.condition} task={args.task_id} primary={spec['primary_object']} "
        f"target={spec['target_body']} fixture={spec['fixture_body']} "
        f"multi={spec['multi_object']}",
        flush=True,
    )

    records = []
    plan_latencies: list[float] = []
    policy_latencies: list[float] = []
    oracle_latencies: list[float] = []
    first_action_latencies: list[float] = []
    episode_wall_times: list[float] = []
    episode_path = output_dir / "episode_results.jsonl"
    started_clock = time.perf_counter()
    try:
        with open(episode_path, "w", encoding="utf-8") as episode_file:
            for episode in range(args.trials):
                set_seed(args.seed + task_index * 100_000 + episode)
                env.seed(0)
                env.reset()
                obs = env.set_init_state(initial_states[episode])
                phase_state = {"phase": 0}
                action_queue: deque = deque()
                episode_plan_latencies: list[float] = []
                episode_policy_latencies: list[float] = []
                episode_oracle_latencies: list[float] = []
                executed_steps = 0
                success = False
                episode_started = time.perf_counter()
                for step in range(args.max_steps + args.warmup_steps):
                    if step < args.warmup_steps:
                        obs, _, _, _ = env.step(get_libero_dummy_action())
                        continue
                    if not action_queue:
                        phase = int(phase_state["phase"])
                        plan_started = time.perf_counter()
                        if args.condition == "D3":
                            update_phase(entry, env, obs, phase_state)
                            phase = int(phase_state["phase"])
                        condition = _condition_for(
                            condition_d0, condition_oracle, args.condition, phase
                        )
                        oracle_started = time.perf_counter()
                        geom_t = None
                        if adapter is not None:
                            if args.condition == "D3":
                                source_body, target_body = step_bodies(
                                    spec, condition_oracle, phase
                                )
                                geom = geometry_vector(
                                    env,
                                    spec,
                                    obs["robot0_gripper_qpos"],
                                    source_body=source_body,
                                    target_body=target_body,
                                )
                            else:
                                geom = geometry_vector(
                                    env, spec, obs["robot0_gripper_qpos"]
                                )
                            geom_t = torch.from_numpy(geom).float().unsqueeze(0).to(device)
                        oracle_latency = (time.perf_counter() - oracle_started) * 1000.0
                        pixel = _pixel_tensor(obs, image_size, device)
                        state = None
                        if config.model.get("use_proprio", True):
                            state = torch.from_numpy(get_libero_proprio(obs)).reshape(1, -1).to(device)
                        policy_started = time.perf_counter()
                        with torch.inference_mode(), torch.amp.autocast(
                            "cuda", dtype=torch.bfloat16, enabled=use_bf16
                        ):
                            base_action = policy.predict_action(pixel, state, [condition])
                        policy_latency = (time.perf_counter() - policy_started) * 1000.0
                        if adapter is not None:
                            with torch.inference_mode():
                                residual = adapter(
                                    geom_t,
                                    task_embedding_oracle,
                                    base_action.float().flatten(1),
                                )
                            action_norm = base_action.float() + residual.reshape_as(base_action)
                        else:
                            action_norm = base_action
                        actions = policy.denormalize_action(action_norm)[0].float().cpu().numpy()
                        if not np.isfinite(actions).all():
                            raise RuntimeError("policy produced non-finite actions")
                        plan_latency = (time.perf_counter() - plan_started) * 1000.0
                        episode_plan_latencies.append(plan_latency)
                        episode_policy_latencies.append(policy_latency)
                        episode_oracle_latencies.append(oracle_latency)
                        plan_latencies.append(plan_latency)
                        policy_latencies.append(policy_latency)
                        oracle_latencies.append(oracle_latency)
                        if len(episode_plan_latencies) == 1:
                            first_action_latencies.append(plan_latency)
                        action_queue.extend(actions[: args.execution_horizon])
                    action = action_queue.popleft().copy()
                    action[-1] = np.clip(action[-1], -1.0, 1.0)
                    obs, _, done, _ = env.step(action.tolist())
                    executed_steps += 1
                    if args.condition == "D3":
                        update_phase(entry, env, obs, phase_state)
                    if done:
                        success = True
                        break
                wall_time = time.perf_counter() - episode_started
                episode_wall_times.append(wall_time)
                record = {
                    "condition": args.condition,
                    "task_id": args.task_id,
                    "task_name": task_name,
                    "episode": episode,
                    "success": bool(success),
                    "steps": executed_steps,
                    "plan_calls": len(episode_plan_latencies),
                    "first_action_latency_ms": (
                        float(episode_plan_latencies[0]) if episode_plan_latencies else 0.0
                    ),
                    "plan_latency_ms_mean": (
                        float(np.mean(episode_plan_latencies)) if episode_plan_latencies else 0.0
                    ),
                    "plan_latencies_ms": [round(float(v), 4) for v in episode_plan_latencies],
                    "plan_latency_ms_p50": _percentile(episode_plan_latencies, 0.50),
                    "plan_latency_ms_p95": _percentile(episode_plan_latencies, 0.95),
                    "plan_latency_ms_p99": _percentile(episode_plan_latencies, 0.99),
                    "policy_latency_ms_mean": (
                        float(np.mean(episode_policy_latencies)) if episode_policy_latencies else 0.0
                    ),
                    "oracle_latency_ms_mean": (
                        float(np.mean(episode_oracle_latencies)) if episode_oracle_latencies else 0.0
                    ),
                    "episode_wall_time_s": wall_time,
                    "final_phase": int(phase_state["phase"]),
                    "goal_predicates": phase_state.get("predicates", []),
                }
                records.append(record)
                episode_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                episode_file.flush()
                print(
                    f"{args.task_id} ep={episode} success={success} steps={executed_steps} "
                    f"phase={phase_state['phase']} plan_calls={len(episode_plan_latencies)} "
                    f"plan_p50={_percentile(episode_plan_latencies, 0.5):.2f}ms "
                    f"first={record['first_action_latency_ms']:.2f}ms wall={wall_time:.2f}s",
                    flush=True,
                )
    finally:
        env.close()

    total_successes = sum(int(r["success"]) for r in records)
    total_episodes = len(records)
    summary = {
        "condition": args.condition,
        "task_id": args.task_id,
        "task_name": task_name,
        "categories": list(entry["categories"]),
        "trials": args.trials,
        "successes": total_successes,
        "episodes": total_episodes,
        "success_rate": total_successes / max(total_episodes, 1),
        "plan_calls": len(plan_latencies),
        "plan_latency_ms_mean": float(np.mean(plan_latencies)) if plan_latencies else 0.0,
        "plan_latency_ms_p50": _percentile(plan_latencies, 0.50),
        "plan_latency_ms_p95": _percentile(plan_latencies, 0.95),
        "plan_latency_ms_p99": _percentile(plan_latencies, 0.99),
        "policy_latency_ms_mean": float(np.mean(policy_latencies)) if policy_latencies else 0.0,
        "oracle_latency_ms_mean": float(np.mean(oracle_latencies)) if oracle_latencies else 0.0,
        "first_action_latency_ms_mean": (
            float(np.mean(first_action_latencies)) if first_action_latencies else 0.0
        ),
        "first_action_latency_ms_p95": _percentile(first_action_latencies, 0.95),
        "episode_wall_time_s_mean": (
            float(np.mean(episode_wall_times)) if episode_wall_times else 0.0
        ),
        "elapsed_seconds": time.perf_counter() - started_clock,
        "records": records,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"DONE {args.condition} {args.task_id}: {total_successes}/{total_episodes} "
        f"plan_p50={summary['plan_latency_ms_p50']:.2f}ms "
        f"plan_p95={summary['plan_latency_ms_p95']:.2f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
