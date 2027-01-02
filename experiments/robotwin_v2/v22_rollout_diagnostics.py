"""V2.2 P0.2/P0.3/P0.4 rollout diagnostics for existing raw-causal checkpoints.

Runs chunked, offline block rollouts on demonstration observations with:
- modes: teacher_history (expert history + expert state gripper command),
  self_history (own last executed action as history; state gripper command still
  expert), self_command (own last action as history AND in the state gripper
  command slots; measured qpos/images remain expert);
- re-planning horizons H=16/8/4 with a 32-step predicted chunk; only the first H
  actions are executed, then a new observation is taken at t+H;
- ExecAll / ExecH / first-step / Active-motion / Delta Action / gripper event F1
  at +/-1/2/4/8 steps from stitched executed sequences, action smoothness, and
  per-decision policy latency (offline batched).

This is an offline diagnostic on expert observations, not physical closed loop.
Trajectories are saved as npz for the separate gripper trajectory analyzer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .checkpoint import load_v2_checkpoint
from .data import make_v2_dataset, v2_collate_fn
from .detailed_eval import _event_counts
from .metrics import evaluation_config
from .self_history_rollout_probe import _episode_groups
from .train_v2 import prepare_batch

MODES = ("teacher_history", "self_history", "self_command")
GRIPPER = [6, 13]
ARM_LEFT = [0, 1, 2, 3, 4, 5]
ARM_RIGHT = [7, 8, 9, 10, 11, 12]
TOLERANCES = (1, 2, 4, 8)


def _weighted_step_l1(policy: Any, pred_norm: torch.Tensor, target_raw: torch.Tensor) -> torch.Tensor:
    target_norm = policy.normalize_action(target_raw).float()
    weights = torch.ones(14, device=pred_norm.device, dtype=torch.float32)
    weights[GRIPPER] = float(policy.gripper_loss_weight)
    return ((pred_norm.float() - target_norm).abs() * weights).sum(-1) / weights.sum()


def _event_totals(
    episode_preds: dict[int, np.ndarray],
    episode_targets: dict[int, np.ndarray],
    episode_prev: dict[int, np.ndarray | None],
    episode_tasks: dict[int, str],
    tolerance: int,
    horizon: int,
) -> dict[str, Any]:
    totals = {
        name: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "timing_abs": 0.0, "matched": 0.0}
        for name in ("left", "right")
    }
    by_task: dict[str, dict[str, dict[str, float]]] = {}
    for episode_id in sorted(episode_preds):
        pred = episode_preds[episode_id]
        target = episode_targets[episode_id]
        if len(pred) == 0:
            continue
        previous = episode_prev.get(episode_id)
        if previous is not None:
            pred = np.concatenate([previous[None], pred], axis=0)
            target = np.concatenate([previous[None], target], axis=0)
        task = episode_tasks.get(episode_id, "unknown")
        mask = np.ones(len(pred), dtype=bool)
        for g, name in enumerate(("left", "right")):
            counts = _event_counts(
                target[:, GRIPPER[g]] >= 0.5,
                pred[:, GRIPPER[g]] >= 0.5,
                mask,
                tolerance=tolerance,
            )
            for key in ("tp", "fp", "fn", "matched"):
                totals[name][key] += counts[key]
                by_task.setdefault(task, {}).setdefault(
                    name, {"tp": 0.0, "fp": 0.0, "fn": 0.0, "timing_abs": 0.0, "matched": 0.0}
                )[key] += counts[key]
            totals[name]["timing_abs"] += counts["timing_abs"]
            by_task[task][name]["timing_abs"] += counts["timing_abs"]
    overall = {
        key: totals["left"][key] + totals["right"][key]
        for key in ("tp", "fp", "fn", "timing_abs", "matched")
    }

    def f1(counts: dict[str, float]) -> dict[str, Any]:
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        return {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": tp / (tp + fp) if tp + fp > 0 else None,
            "recall": tp / (tp + fn) if tp + fn > 0 else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None,
            "mean_abs_timing_error": (
                counts["timing_abs"] / counts["matched"] if counts["matched"] > 0 else None
            ),
        }

    return {
        "tolerance": tolerance,
        "overall": f1(overall),
        "left": f1(totals["left"]),
        "right": f1(totals["right"]),
        "by_task": {
            task: {name: f1(counts) for name, counts in names.items()}
            for task, names in sorted(by_task.items())
        },
    }


def _smoothness(
    episode_preds: dict[int, np.ndarray],
    episode_targets: dict[int, np.ndarray],
    episode_boundaries: dict[int, list[int]],
    policy: Any,
) -> dict[str, Any]:
    boundary_pred, boundary_target = [], []
    within_pred, within_target = [], []
    lo = policy.action_min.detach().float().cpu()
    hi = policy.action_max.detach().float().cpu()
    weights = torch.ones(14, dtype=torch.float32)
    weights[GRIPPER] = float(policy.gripper_loss_weight)
    wsum = weights.sum()

    def norm(values: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(values).float()
        return 2.0 * (x - lo) / (hi - lo).clamp_min(1e-6) - 1.0

    for episode_id in sorted(episode_preds):
        pred_raw = episode_preds[episode_id]
        target_raw = episode_targets[episode_id]
        if len(pred_raw) < 2:
            continue
        pred_norm = norm(pred_raw)
        target_norm = norm(target_raw)
        pred_jump = ((pred_norm[1:] - pred_norm[:-1]).abs() * weights).sum(-1) / wsum
        target_jump = ((target_norm[1:] - target_norm[:-1]).abs() * weights).sum(-1) / wsum
        boundaries = set(int(b) for b in episode_boundaries.get(episode_id, []) if 0 < int(b) < len(pred_raw))
        for i in range(len(pred_jump)):
            step_index = i + 1
            if step_index in boundaries:
                boundary_pred.append(float(pred_jump[i]))
                boundary_target.append(float(target_jump[i]))
            else:
                within_pred.append(float(pred_jump[i]))
                within_target.append(float(target_jump[i]))

    def mean(values: list[float]) -> float | None:
        return float(np.mean(values)) if values else None

    return {
        "boundary_jumps": len(boundary_pred),
        "within_jumps": len(within_pred),
        "pred_boundary_jump": mean(boundary_pred),
        "target_boundary_jump": mean(boundary_target),
        "pred_within_jump": mean(within_pred),
        "target_within_jump": mean(within_target),
        "pred_all_jump": mean(boundary_pred + within_pred),
        "target_all_jump": mean(boundary_target + within_target),
    }


def _new_bucket() -> dict[str, Any]:
    return {
        "blocks": 0,
        "exec_steps": 0,
        "exec_sum": 0.0,
        "first_sum": 0.0,
        "first_n": 0,
        "exec_h_sum": 0.0,
        "full32_sum": 0.0,
        "raw_sum": 0.0,
        "raw_n": 0,
        "arm_left_sum": 0.0,
        "arm_right_sum": 0.0,
        "grip_sum": 0.0,
        "active_sum": 0.0,
        "active_n": 0,
        "delta_sum": 0.0,
        "delta_n": 0,
        "motion_sum": 0.0,
        "motion_n": 0,
    }


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    def ratio(num: str, den: str) -> float | None:
        value = bucket[den]
        return bucket[num] / value if value else None

    return {
        "blocks": bucket["blocks"],
        "exec_steps": bucket["exec_steps"],
        "exec_all_l1": ratio("exec_sum", "exec_steps"),
        "exec_h_l1": ratio("exec_h_sum", "blocks"),
        "first_step_l1": ratio("first_sum", "first_n"),
        "full32_l1": ratio("full32_sum", "blocks"),
        "raw_mae_all": ratio("raw_sum", "raw_n"),
        "arm_left_mae_all": ratio("arm_left_sum", "raw_n"),
        "arm_right_mae_all": ratio("arm_right_sum", "raw_n"),
        "gripper_mae_all": ratio("grip_sum", "raw_n"),
        "active_all_l1": ratio("active_sum", "active_n"),
        "delta_all_l1": ratio("delta_sum", "delta_n"),
        "motion_mean": ratio("motion_sum", "motion_n"),
        "active_fraction": ratio("active_n", "motion_n"),
    }


def _combine_finalized(buckets: dict[str, dict[str, Any]], tasks: list[str]) -> dict[str, Any]:
    """Combine raw per-task sums into step/block-pooled and task-equal metrics."""
    by_task = {task: _finalize_bucket(buckets[task]) for task in tasks}

    def pooled(num: str, den: str) -> float | None:
        total_num = sum(buckets[t][num] for t in tasks)
        total_den = sum(buckets[t][den] for t in tasks)
        return total_num / total_den if total_den else None

    def task_equal(key: str) -> float | None:
        vals = [by_task[t].get(key) for t in tasks if by_task[t].get(key) is not None]
        return float(np.mean(vals)) if vals else None

    pooled_metrics = {
        "exec_all_l1": pooled("exec_sum", "exec_steps"),
        "exec_h_l1": pooled("exec_h_sum", "blocks"),
        "first_step_l1": pooled("first_sum", "first_n"),
        "full32_l1": pooled("full32_sum", "blocks"),
        "raw_mae_all": pooled("raw_sum", "raw_n"),
        "arm_left_mae_all": pooled("arm_left_sum", "raw_n"),
        "arm_right_mae_all": pooled("arm_right_sum", "raw_n"),
        "gripper_mae_all": pooled("grip_sum", "raw_n"),
        "active_all_l1": pooled("active_sum", "active_n"),
        "delta_all_l1": pooled("delta_sum", "delta_n"),
        "motion_mean": pooled("motion_sum", "motion_n"),
        "active_fraction": pooled("active_n", "motion_n"),
    }
    keys = list(pooled_metrics)
    return {
        "frame_weighted": {
            "blocks": sum(buckets[t]["blocks"] for t in tasks),
            "exec_steps": sum(buckets[t]["exec_steps"] for t in tasks),
            **pooled_metrics,
        },
        "task_equal": {key: task_equal(key) for key in keys},
        "by_task": by_task,
    }


def run_mode_horizon(
    policy: Any,
    split_config: Any,
    dataset: Any,
    groups: list[dict[str, Any]],
    *,
    mode: str,
    horizon: int,
    device: torch.device,
    batch_size: int,
    use_bf16: bool,
) -> dict[str, Any]:
    episode_tasks = {group["episode_id"]: group["task"] for group in groups}
    episode_key = {group["episode_id"]: group["episode_key"] for group in groups}
    max_len = max(group["length"] for group in groups)
    n_blocks = (max_len + horizon - 1) // horizon
    self_previous: dict[int, np.ndarray] = {}
    episode_preds: dict[int, list[np.ndarray]] = {}
    episode_targets: dict[int, list[np.ndarray]] = {}
    episode_boundaries: dict[int, list[int]] = {}
    episode_prev: dict[int, np.ndarray | None] = {}
    tasks: list[str] = []
    for group in groups:
        if group["task"] not in tasks:
            tasks.append(group["task"])
    buckets = {task: _new_bucket() for task in tasks}
    pred_calls = 0
    forward_seconds = 0.0
    forward_samples = 0
    policy_batches = 0
    decisions = 0
    per_dtype = policy.state_encoder.per_arm_dim
    cmd_indices = (7, 22) if per_dtype == 15 else (7, 15)
    for block in range(n_blocks):
        samples: list[dict[str, Any]] = []
        meta: list[dict[str, Any]] = []
        for group in groups:
            local_t = block * horizon
            if local_t >= group["length"]:
                continue
            ds_index = group["ds_indices"][local_t]
            sample = dict(dataset[ds_index])
            sample["_episode_id"] = group["episode_id"]
            sample["_task"] = group["task"]
            sample["_local_t"] = local_t
            if mode in ("self_history", "self_command") and block > 0:
                if group["episode_id"] in self_previous:
                    previous = np.asarray(self_previous[group["episode_id"]], dtype=np.float32)
                    sample["previous_action"] = torch.from_numpy(previous)
                    sample["previous_action_mask"] = torch.tensor(True)
                    if mode == "self_command":
                        state = sample["state"].clone()
                        state[0, cmd_indices[0]] = float(previous[GRIPPER[0]])
                        state[0, cmd_indices[1]] = float(previous[GRIPPER[1]])
                        sample["state"] = state
            samples.append(sample)
            meta.append(group)
        if not samples:
            break
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            chunk_meta = meta[start : start + batch_size]
            batch = v2_collate_fn(chunk)
            inputs = prepare_batch(batch, policy, split_config, device)
            predict_keys = (
                "pixel_values", "state", "role_input_ids", "role_attention_mask",
                "field_ids", "pixel_attention_mask", "spatial_shapes",
                "phrase_embeddings", "previous_action", "previous_action_mask",
                "current_qpos",
            )
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    torch.cuda.synchronize() if device.type == "cuda" else None
                    t0 = time.perf_counter()
                    output = policy.predict(
                        **{key: inputs[key] for key in predict_keys if key in inputs}
                    )
                    torch.cuda.synchronize() if device.type == "cuda" else None
                    forward_seconds += time.perf_counter() - t0
            forward_samples += len(chunk)
            policy_batches += 1
            decisions += len(chunk)
            pred_norm = output["action"].detach().float()
            target_raw = inputs["action_sequence"].detach().float()
            mask = inputs["action_mask"].detach().bool()
            previous_raw = inputs.get("previous_action")
            previous_mask = inputs.get("previous_action_mask")
            if previous_raw is None:
                previous_raw = torch.zeros(len(chunk), 14, device=device)
                previous_mask = torch.zeros(len(chunk), dtype=torch.bool, device=device)
            pred_raw = policy.denormalize_action(pred_norm).float()
            step_l1 = _weighted_step_l1(policy, pred_norm, target_raw).cpu().numpy()
            errors_raw = (pred_raw - target_raw).abs().cpu().numpy()
            mask_np = mask.cpu().numpy()
            pred_np = pred_raw.cpu().numpy()
            target_np = target_raw.cpu().numpy()
            previous_np = previous_raw.cpu().numpy()
            previous_mask_np = previous_mask.cpu().numpy()
            # motion / delta targets (normalized) for executed range
            target_norm = policy.normalize_action(target_raw).float()
            previous_norm = policy.normalize_action(previous_raw).float()
            target_prev = torch.cat([previous_norm.unsqueeze(1), target_norm[:, :-1]], dim=1)
            weights14 = torch.ones(14, device=device, dtype=torch.float32)
            weights14[GRIPPER] = float(policy.gripper_loss_weight)
            target_motion = (
                (target_norm - target_prev).abs() * weights14
            ).sum(-1) / weights14.sum()
            target_motion_np = target_motion.cpu().numpy()
            pred_norm_np = pred_norm.cpu().numpy()
            target_norm_np = target_norm.cpu().numpy()
            prev_norm_np = previous_norm.cpu().numpy()
            for i, group in enumerate(chunk_meta):
                ep_id = group["episode_id"]
                task = group["task"]
                valid = mask_np[i, :horizon]
                valid_steps = int(valid.sum())
                if valid_steps <= 0:
                    continue
                valid = mask_np[i, :valid_steps]
                exec_pred = pred_np[i, :valid_steps]
                exec_target = target_np[i, :valid_steps]
                if block == 0:
                    initial_prev = previous_np[i] if bool(previous_mask_np[i]) else None
                    episode_prev[ep_id] = initial_prev
                boundaries = episode_boundaries.setdefault(ep_id, [])
                if len(episode_preds.get(ep_id, [])) > 0:
                    boundaries.append(sum(len(x) for x in episode_preds[ep_id]))
                episode_preds.setdefault(ep_id, []).append(exec_pred)
                episode_targets.setdefault(ep_id, []).append(exec_target)
                self_previous[ep_id] = exec_pred[-1]
                b = buckets[task]
                b["blocks"] += 1
                b["exec_steps"] += valid_steps
                b["exec_sum"] += float(step_l1[i, :valid_steps].sum())
                if bool(valid[0]):
                    b["first_sum"] += float(step_l1[i, 0])
                    b["first_n"] += 1
                b["exec_h_sum"] += float(step_l1[i, :valid_steps].mean())
                full_mask = mask_np[i]
                b["full32_sum"] += float((step_l1[i] * full_mask).sum() / max(1, int(full_mask.sum())))
                raw_err_exec = errors_raw[i, :valid_steps]
                b["raw_n"] += valid_steps
                b["raw_sum"] += float(raw_err_exec.mean(axis=-1).sum())
                b["arm_left_sum"] += float(raw_err_exec[:, ARM_LEFT].mean(axis=-1).sum())
                b["arm_right_sum"] += float(raw_err_exec[:, ARM_RIGHT].mean(axis=-1).sum())
                b["grip_sum"] += float(raw_err_exec[:, GRIPPER].mean(axis=-1).sum())
                # active / delta on executed steps
                motion_valid = valid.copy()
                if block == 0:
                    motion_valid[0] = motion_valid[0] and bool(previous_mask_np[i])
                active = motion_valid & (target_motion_np[i, :valid_steps] > 0.01)
                b["active_n"] += int(active.sum())
                b["active_sum"] += float(step_l1[i, :valid_steps][active].sum())
                b["motion_n"] += int(motion_valid.sum())
                b["motion_sum"] += float(target_motion_np[i, :valid_steps][motion_valid].sum())
                # delta error: k=0 uses previous, k>0 previous target step
                weights_np = np.array([1.0] * 6 + [float(policy.gripper_loss_weight)] + [1.0] * 6 + [float(policy.gripper_loss_weight)])
                prev_norm_row = np.concatenate(
                    [prev_norm_np[i][None], target_norm_np[i, :valid_steps - 1]], axis=0
                ) if bool(previous_mask_np[i]) else None
                if prev_norm_row is not None:
                    pred_prev_norm = np.concatenate(
                        [prev_norm_np[i][None], pred_norm_np[i, :valid_steps - 1]], axis=0
                    )
                    delta = np.abs(
                        (pred_norm_np[i, :valid_steps] - pred_prev_norm)
                        - (target_norm_np[i, :valid_steps] - prev_norm_row)
                    )
                    delta_err = (delta * weights_np).sum(-1) / weights_np.sum()
                    b["delta_n"] += int(motion_valid.sum())
                    b["delta_sum"] += float(delta_err[motion_valid].sum())
                else:
                    # without history at t=0 skip step 0
                    if valid_steps > 1:
                        pred_prev_norm = pred_norm_np[i, : valid_steps - 1]
                        target_prev_norm = target_norm_np[i, : valid_steps - 1]
                        delta = np.abs(
                            (pred_norm_np[i, 1:valid_steps] - pred_prev_norm)
                            - (target_norm_np[i, 1:valid_steps] - target_prev_norm)
                        )
                        delta_err = (delta * weights_np).sum(-1) / weights_np.sum()
                        m = motion_valid[1:]
                        b["delta_n"] += int(m.sum())
                        b["delta_sum"] += float(delta_err[m].sum())
    combined = _combine_finalized(buckets, tasks)
    # event summaries + smoothness
    event_summary = {}
    ep_pred_arr = {ep: np.concatenate(v, axis=0) for ep, v in episode_preds.items() if v}
    ep_target_arr = {ep: np.concatenate(v, axis=0) for ep, v in episode_targets.items() if v}
    for tolerance in TOLERANCES:
        event_summary[str(tolerance)] = _event_totals(
            ep_pred_arr, ep_target_arr, episode_prev, episode_tasks, tolerance, horizon
        )
    smooth = _smoothness(ep_pred_arr, ep_target_arr, episode_boundaries, policy)
    result = {
        "mode": mode,
        "horizon": horizon,
        "tasks": tasks,
        "episodes": len(groups),
        "blocks": decisions,
        "decisions": decisions,
        "policy_batches": policy_batches,
        "policy_forward_seconds": round(forward_seconds, 3),
        "policy_forward_samples": forward_samples,
        "policy_ms_per_sample": round(1000.0 * forward_seconds / max(1, forward_samples), 3),
        "policy_ms_per_batch_call": round(1000.0 * forward_seconds / max(1, policy_batches), 3),
        "metrics": combined,
        "gripper_events": event_summary,
        "smoothness": smooth,
        "episode_meta": {
            str(ep): {
                "task": episode_tasks[ep],
                "episode_key": episode_key[ep],
                "executed_steps": int(len(ep_pred_arr[ep])),
                "boundaries": episode_boundaries.get(ep, []),
                "initial_prev": None if episode_prev.get(ep) is None else episode_prev[ep].tolist(),
            }
            for ep in ep_pred_arr
        },
    }
    return result, ep_pred_arr, ep_target_arr, episode_boundaries, episode_prev


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["B2_causal_relarm_no_language", "B3_causal_split_no_language"])
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--modes", nargs="+", default=list(MODES))
    parser.add_argument("--horizons", nargs="+", type=int, default=[16, 8, 4])
    parser.add_argument("--full_modes_horizons", nargs="+", type=int, default=[16])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--output", default="experiments/robotwin_v2/results/mini_ablations/v22/p0/rollout_diagnostics.json")
    parser.add_argument("--trajectory_dir", default="experiments/robotwin_v2/results/mini_ablations/v22/p0/trajectories")
    args = parser.parse_args()
    device = torch.device(args.device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    trajectory_dir = Path(args.trajectory_dir)
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "probe": "V2.2 P0.2-0.4 rollout diagnostics",
        "modes": list(args.modes),
        "horizons": list(args.horizons),
        "full_modes_horizons": list(args.full_modes_horizons),
        "variants": {},
    }
    for variant in args.variants:
        checkpoint = Path(args.save_dir) / variant / "best.pt"
        if not checkpoint.exists():
            print(f"[rollout] skip {variant}: missing {checkpoint}", flush=True)
            continue
        policy, ckpt = load_v2_checkpoint(checkpoint, device=device)
        policy.eval()
        base_config = __import__("omegaconf").OmegaConf.create(ckpt["config"])
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        variant_result = {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_epoch": ckpt.get("epoch"),
            "action_representation": getattr(policy, "action_representation", "absolute"),
            "splits": {},
        }
        for split in args.splits:
            split_config = evaluation_config(base_config, split)
            dataset = make_v2_dataset(split_config)
            groups = _episode_groups(dataset)
            split_result: dict[str, Any] = {"episodes": len(groups), "tasks": [], "runs": {}}
            for horizon in args.horizons:
                modes = args.modes if horizon in args.full_modes_horizons else ["self_history"]
                for mode in modes:
                    print(f"[rollout] {variant} {split} H={horizon} mode={mode}", flush=True)
                    result, ep_pred, ep_target, ep_boundaries, ep_prev = run_mode_horizon(
                        policy, split_config, dataset, groups,
                        mode=mode, horizon=horizon, device=device,
                        batch_size=args.batch_size, use_bf16=use_bf16,
                    )
                    key = f"{mode}_H{horizon}"
                    split_result["runs"][key] = result
                    split_result["tasks"] = result["tasks"]
                    npz_path = trajectory_dir / f"{variant}_{split}.npz"
                    arrays = {}
                    if npz_path.exists():
                        with np.load(npz_path) as existing:
                            arrays.update({k: existing[k] for k in existing.files})
                    for ep, pred in ep_pred.items():
                        arrays[f"{key}_{ep}_pred"] = pred.astype(np.float32)
                        arrays[f"{key}_{ep}_target"] = ep_target[ep].astype(np.float32)
                        arrays[f"{key}_{ep}_boundaries"] = np.asarray(
                            ep_boundaries.get(ep, []), dtype=np.int32
                        )
                        prev = ep_prev.get(ep)
                        arrays[f"{key}_{ep}_prev"] = (
                            np.asarray(prev, dtype=np.float32)
                            if prev is not None
                            else np.zeros((0,), dtype=np.float32)
                        )
                    np.savez_compressed(npz_path, **arrays)
                    print(
                        f"[rollout] {variant} {split} {key}: exec_all={result['metrics']['frame_weighted']['exec_all_l1']:.5f} "
                        f"first={result['metrics']['frame_weighted']['first_step_l1']:.5f} "
                        f"active={result['metrics']['frame_weighted']['active_all_l1']} "
                        f"eventF1(1)={result['gripper_events']['1']['overall']['f1']} "
                        f"ms/sample={result['policy_ms_per_sample']}",
                        flush=True,
                    )
            variant_result["splits"][split] = split_result
        payload["variants"][variant] = variant_result
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[rollout] wrote partial {output}", flush=True)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
