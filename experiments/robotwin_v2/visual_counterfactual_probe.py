"""V2.2 P0.1 visual counterfactual probe for B2/B3.

Keeps state/history/targets fixed and replaces only the current RGB image:

- V0_correct: the real current frame.
- V1_gray: constant gray image (out-of-distribution control; not alone evidence).
- V2_same_task_other_episode: another episode of the same task (same time fraction).
- V3_same_episode_wrong_time: same episode, shifted by half the episode.
- V4_cross_task: an episode from another task (val uses blind click_alarmclock).
- V5_fixed_initial: the first frame of the same episode repeated for every frame.

Fast path: the visual tower + fusion are evaluated once per image/condition and
cached; state/history embeddings are computed once per sample; action heads are
then evaluated per condition. For no_language checkpoints (B2/B3) the semantic
tokens are fixed learned role biases, so this reproduces policy.predict. A small
verification compares the cached path against policy.predict on V0.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from dataloader.robotwin_dataset import read_images

from .checkpoint import load_v2_checkpoint
from .data import make_v2_dataset
from .detailed_eval import _event_counts
from .image import prepare_siglip_batch
from .metrics import evaluation_config

CONDITIONS = (
    "V0_correct",
    "V1_gray",
    "V2_same_task_other_episode",
    "V3_same_episode_wrong_time",
    "V4_cross_task",
    "V5_fixed_initial",
)
SPLITS = ("val", "blind")
ARM_LEFT = [0, 1, 2, 3, 4, 5]
ARM_RIGHT = [7, 8, 9, 10, 11, 12]
GRIPPER = [6, 13]


class FrameSource:
    def __init__(self, base: Any) -> None:
        self.base = base
        self.root = Path(base.root)
        self.episodes = list(base.episodes)
        self.frames = base.frames
        self.ends = np.asarray(base.ends, dtype=np.int64)
        self.cameras = list(base.cameras)
        self.size = tuple(base.size)
        self.task_names = list(base.task_names)
        self.episodes_by_task: dict[str, list[int]] = {}
        for ep_id, episode in enumerate(self.episodes):
            task = self.task_names[int(episode[1])]
            self.episodes_by_task.setdefault(task, []).append(ep_id)

    def read(self, episode_id: int, local_t: int) -> torch.Tensor:
        rel, _, length, _, _, offsets = self.episodes[int(episode_id)]
        start = int(self.ends[int(episode_id)]) - int(length)
        frame_id = int(self.frames[start + int(local_t)])
        images = read_images(self.root / rel, offsets, self.cameras, (frame_id,), self.size)
        return images[0]  # [1, 3, H, W] uint8


def _collect_samples(dataset: Any, stride: int) -> dict[str, Any]:
    base = dataset.base_dataset
    source = FrameSource(base)
    ends = source.ends
    indices = (
        np.asarray(dataset.indices, dtype=np.int64)
        if getattr(dataset, "indices", None) is not None
        else np.arange(len(base), dtype=np.int64)
    )
    episode_ids = np.searchsorted(ends, indices, side="right")
    rank: dict[int, int] = {}
    for task, eps in source.episodes_by_task.items():
        for i, ep_id in enumerate(eps):
            rank[ep_id] = i
    rows: list[dict[str, Any]] = []
    for ds_index, base_index, ep_id in zip(range(len(indices)), indices, episode_ids):
        ep_id = int(ep_id)
        task = source.task_names[int(source.episodes[ep_id][1])]
        length = int(source.episodes[ep_id][2])
        start = int(ends[ep_id]) - length
        local_t = int(base_index) - start
        if local_t % stride != 0:
            continue
        shift = int(getattr(base, "action_shift", 0))
        target_idx = local_t + shift + np.arange(32)
        mask = target_idx < length
        mask16 = mask & (np.arange(32) < 16)
        if not mask16.any():
            continue
        rows.append(
            {
                "ds_index": int(ds_index),
                "base_index": int(base_index),
                "episode_id": ep_id,
                "task": task,
                "rank": rank[ep_id],
                "t": local_t,
                "length": length,
                "start": start,
                "shift": shift,
                "target_idx": target_idx,
                "mask": mask,
                "mask16": mask16,
            }
        )
    return {"source": source, "rows": rows, "base": base}


def _sample_tensors(samples: dict[str, Any], base: Any) -> dict[str, torch.Tensor]:
    rows = samples["rows"]
    n = len(rows)
    vectors = base.vectors
    qpos = base.qpos_vectors
    if qpos is None:
        raise ValueError("visual counterfactual probe requires qpos_vectors_path (A2/A3 states)")
    state = np.zeros((n, 30), dtype=np.float32)
    previous = np.zeros((n, 14), dtype=np.float32)
    previous_mask = np.zeros(n, dtype=bool)
    qpos14 = np.zeros((n, 14), dtype=np.float32)
    target = np.zeros((n, 32, 14), dtype=np.float32)
    mask = np.zeros((n, 32), dtype=bool)
    for i, row in enumerate(rows):
        idx = row["base_index"]
        s16 = np.asarray(vectors[idx, 14:30], dtype=np.float32)
        q = np.asarray(qpos[idx], dtype=np.float32)
        state[i] = np.concatenate([s16[:8], q[:7], s16[8:], q[7:]])
        qpos14[i] = q
        start, t, length, shift = row["start"], row["t"], row["length"], row["shift"]
        prev_local = t + shift - 1
        previous_mask[i] = prev_local >= 0
        if prev_local >= 0:
            previous[i] = vectors[start + min(prev_local, length - 1), :14]
        clamped = np.minimum(row["target_idx"], length - 1)
        target[i] = vectors[start + clamped, :14]
        mask[i] = row["mask"]
    return {
        "state": torch.from_numpy(state),
        "previous": torch.from_numpy(previous),
        "previous_mask": torch.from_numpy(previous_mask),
        "qpos": torch.from_numpy(qpos14),
        "target": torch.from_numpy(target),
        "mask": torch.from_numpy(mask),
    }


def _encode_state_history(
    policy: Any, tensors: dict[str, torch.Tensor], device: torch.device, batch: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(tensors["state"])
    robot_parts, hist_parts = [], []
    with torch.inference_mode():
        for start in range(0, n, batch):
            end = min(n, start + batch)
            state = tensors["state"][start:end].to(device)
            prev = tensors["previous"][start:end].to(device)
            pmask = tensors["previous_mask"][start:end].to(device)
            robot = policy.state_encoder(policy.normalize_state(state))["flat"]
            history = policy.previous_action_encoder(
                policy.normalize_action(prev), pmask
            )
            robot_parts.append(robot)
            hist_parts.append(history)
    return torch.cat(robot_parts, dim=0), torch.cat(hist_parts, dim=0)


def _semantic_tokens(policy: Any, device: torch.device) -> torch.Tensor:
    if policy.semantic_mode != "none":
        raise NotImplementedError(
            "fast visual counterfactual caching currently supports no_language (semantic_mode='none') checkpoints only"
        )
    with torch.inference_mode():
        zeros = torch.zeros(1, 3, policy.backbone.text_dim, device=device)
        return policy.encode_semantics(phrase_embeddings=zeros)  # [1, 3, 384]


def _encode_visual(
    policy: Any, raw_frames: torch.Tensor, sem: torch.Tensor, use_bf16: bool
) -> torch.Tensor:
    batch = raw_frames.shape[0]
    processed = prepare_siglip_batch(policy.backbone, raw_frames)
    with torch.inference_mode(), torch.amp.autocast(
        "cuda", dtype=torch.bfloat16, enabled=use_bf16
    ):
        vision = policy.backbone.encode_vision(
            processed["pixel_values"],
            pixel_attention_mask=processed.get("pixel_attention_mask"),
            spatial_shapes=processed.get("spatial_shapes"),
        )
        fused = policy.fusion(vision.patch_tokens, sem.expand(batch, -1, -1), vision.mask)
        return torch.cat(
            [fused["source"], fused["target"], fused["scene"], fused["task"]], dim=-1
        )


def _alt_mapping(
    split: str,
    tasks: list[str],
    samples: dict[str, Any],
    alt_source: FrameSource | None,
) -> dict[str, list[tuple[FrameSource, int, int] | None]]:
    source: FrameSource = samples["source"]
    rows = samples["rows"]
    mapping: dict[str, list[tuple[FrameSource, int, int] | None]] = {
        condition: [None] * len(rows) for condition in CONDITIONS
    }
    for i, row in enumerate(rows):
        ep_id, t, length, task, rank = (
            row["episode_id"],
            row["t"],
            row["length"],
            row["task"],
            row["rank"],
        )
        mapping["V0_correct"][i] = (source, ep_id, t)
        # V1_gray handled separately (constant image)
        eps_same = source.episodes_by_task[task]
        alt_ep = eps_same[(rank + 1) % len(eps_same)]
        alt_len = int(source.episodes[alt_ep][2])
        alt_t = int(round(t * max(alt_len - 1, 0) / max(length - 1, 1)))
        mapping["V2_same_task_other_episode"][i] = (source, alt_ep, min(alt_t, alt_len - 1))
        mapping["V3_same_episode_wrong_time"][i] = (
            source,
            ep_id,
            (t + max(1, length // 2)) % length,
        )
        if len(tasks) > 1:
            alt_task = tasks[(tasks.index(task) + 1) % len(tasks)]
            alt_eps = source.episodes_by_task[alt_task]
            alt_ep = alt_eps[rank % len(alt_eps)]
            alt_source_use = source
        else:
            if alt_source is None:
                raise ValueError("cross-task val condition needs an alternate split source")
            alt_task = alt_source.task_names[0]
            alt_eps = alt_source.episodes_by_task[alt_task]
            alt_ep = alt_eps[rank % len(alt_eps)]
            alt_source_use = alt_source
        alt_len = int(alt_source_use.episodes[alt_ep][2])
        alt_t = int(round(t * max(alt_len - 1, 0) / max(length - 1, 1)))
        mapping["V4_cross_task"][i] = (
            alt_source_use,
            alt_ep,
            min(alt_t, alt_len - 1),
        )
        mapping["V5_fixed_initial"][i] = (source, ep_id, 0)
    return mapping


def _empty_metric_bucket() -> dict[str, Any]:
    return {
        "frames": 0,
        "sums": {},
        "counts": {},
        "events": {
            name: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "timing_abs": 0.0, "matched": 0.0}
            for name in ("left", "right")
        },
        "arm_dom": {"correct": 0, "count": 0},
    }


def _add_frame_metrics(
    bucket: dict[str, Any],
    values: dict[str, float | None],
    events: dict[str, dict[str, float]],
    arm_dom: tuple[bool, bool],
) -> None:
    bucket["frames"] += 1
    for key, value in values.items():
        if value is None:
            continue
        bucket["sums"][key] = bucket["sums"].get(key, 0.0) + float(value)
        bucket["counts"][key] = bucket["counts"].get(key, 0) + 1
    for name in ("left", "right"):
        for key in ("tp", "fp", "fn", "timing_abs", "matched"):
            bucket["events"][name][key] += float(events[name][key])
    if arm_dom[0]:
        bucket["arm_dom"]["count"] += 1
        bucket["arm_dom"]["correct"] += int(arm_dom[1])


def _event_summary(bucket: dict[str, Any]) -> dict[str, Any]:
    def f1(counts: dict[str, float]) -> dict[str, Any]:
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp > 0 else None
        recall = tp / (tp + fn) if tp + fn > 0 else None
        value = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None
        return {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": precision,
            "recall": recall,
            "f1": value,
            "mean_abs_timing_error": (
                counts["timing_abs"] / counts["matched"] if counts["matched"] > 0 else None
            ),
        }

    overall = {
        key: bucket["events"]["left"][key] + bucket["events"]["right"][key]
        for key in ("tp", "fp", "fn", "timing_abs", "matched")
    }
    return {
        "left": f1(bucket["events"]["left"]),
        "right": f1(bucket["events"]["right"]),
        "overall": f1(overall),
    }


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    metrics = {
        key: bucket["sums"][key] / bucket["counts"][key]
        for key in bucket["sums"]
        if bucket["counts"][key] > 0
    }
    arm = bucket["arm_dom"]
    return {
        "frames": bucket["frames"],
        "metrics": metrics,
        "gripper_events": _event_summary(bucket),
        "arm_dominance": {
            "accuracy": arm["correct"] / arm["count"] if arm["count"] > 0 else None,
            "count": arm["count"],
        },
    }


def _frame_values(
    pred_norm: torch.Tensor,
    target_raw: torch.Tensor,
    mask: torch.Tensor,
    previous_raw: torch.Tensor,
    previous_mask: torch.Tensor,
    policy: Any,
    qpos: torch.Tensor,
) -> tuple[list[dict[str, float | None]], list[dict[str, dict[str, float]]], list[tuple[bool, bool]]]:
    device = policy.action_min.device
    pred_norm = pred_norm.detach().to(device).float()
    target_raw = target_raw.detach().to(device).float()
    mask = mask.detach().to(device).bool()
    target_norm = policy.normalize_action(target_raw).float()
    weights = torch.ones(14, device=pred_norm.device, dtype=torch.float32)
    weights[GRIPPER] = float(policy.gripper_loss_weight)
    weight_sum = weights.sum()
    errors_norm = (pred_norm - target_norm).abs()
    step_l1 = (errors_norm * weights).sum(dim=-1) / weight_sum
    pred_raw = policy.denormalize_action(pred_norm).float()
    errors_raw = (pred_raw - target_raw).abs()
    mask_f = mask.float()
    counts = mask_f.sum(dim=1).clamp_min(1.0)
    step_idx = torch.arange(32, device=mask.device).unsqueeze(0)
    mask16 = mask & (step_idx < 16)
    counts16 = mask16.float().sum(dim=1).clamp_min(1.0)
    # motion/delta diagnostics
    prev_raw = previous_raw.detach().to(device).float()
    prev_norm = policy.normalize_action(prev_raw).float()
    prev_available = previous_mask.detach().to(device).bool()
    target_prev = torch.cat([prev_norm.unsqueeze(1), target_norm[:, :-1]], dim=1)
    pred_prev = torch.cat([prev_norm.unsqueeze(1), pred_norm[:, :-1]], dim=1)
    motion_valid = mask.clone()
    motion_valid[:, 0] = motion_valid[:, 0] & prev_available
    target_motion = ((target_norm - target_prev).abs() * weights).sum(-1) / weight_sum
    delta_err = (
        ((pred_norm - pred_prev) - (target_norm - target_prev)).abs() * weights
    ).sum(-1) / weight_sum
    mask16_motion = mask16 & motion_valid
    mask16_active = mask16 & (target_motion > 0.01)
    motion_counts = mask16_motion.float().sum(dim=1)
    active_counts = mask16_active.float().sum(dim=1)

    def group_mae(group: list[int]) -> torch.Tensor:
        return (errors_raw[..., group] * mask16.float().unsqueeze(-1)).sum(
            dim=(1, 2)
        ) / (counts16 * len(group))

    arm_l16 = group_mae(ARM_LEFT)
    arm_r16 = group_mae(ARM_RIGHT)
    grip16 = group_mae(GRIPPER)
    raw16 = (errors_raw * mask16.float().unsqueeze(-1)).sum(dim=(1, 2)) / (counts16 * 14)
    frame_l1 = (step_l1 * mask_f).sum(dim=1) / counts
    exec16 = (step_l1 * mask16.float()).sum(dim=1) / counts16
    active16 = (step_l1 * mask16_active.float()).sum(dim=1) / active_counts.clamp_min(1.0)
    delta16 = (delta_err * mask16_motion.float()).sum(dim=1) / motion_counts.clamp_min(1.0)
    active_frac = active_counts / motion_counts.clamp_min(1.0)
    motion_mean = (target_motion * mask16_motion.float()).sum(dim=1) / motion_counts.clamp_min(1.0)
    target_open = (target_raw[..., GRIPPER] >= 0.5).cpu().numpy()
    pred_open = (pred_raw[..., GRIPPER] >= 0.5).cpu().numpy()
    mask_np = mask.cpu().numpy()
    # dominant arm: mean |arm displacement from current measured arm qpos|
    qpos = qpos.detach().to(device).float()
    q_arm = torch.cat([qpos[:, :6], qpos[:, 7:13]], dim=-1)
    target_arm = torch.cat([target_raw[..., ARM_LEFT], target_raw[..., ARM_RIGHT]], dim=-1)
    pred_arm = torch.cat([pred_raw[..., ARM_LEFT], pred_raw[..., ARM_RIGHT]], dim=-1)
    active16f = mask16.float().unsqueeze(-1)
    target_disp = ((target_arm - q_arm.unsqueeze(1)).abs() * active16f).sum(
        dim=(1, 2)
    ) / (counts16 * 12)
    pred_disp = ((pred_arm - q_arm.unsqueeze(1)).abs() * active16f).sum(
        dim=(1, 2)
    ) / (counts16 * 12)

    values: list[dict[str, float | None]] = []
    events: list[dict[str, dict[str, float]]] = []
    doms: list[tuple[bool, bool]] = []
    for i in range(pred_norm.shape[0]):
        has16 = float(mask16[i].float().sum()) > 0
        has_motion = float(motion_counts[i]) > 0
        has_active = float(active_counts[i]) > 0
        values.append(
            {
                "exec16_l1": float(exec16[i]) if has16 else None,
                "prefix1_l1": float(step_l1[i, 0]) if bool(mask[i, 0]) else None,
                "full32_l1": float(frame_l1[i]),
                "raw16_mae": float(raw16[i]) if has16 else None,
                "arm_left16_mae": float(arm_l16[i]) if has16 else None,
                "arm_right16_mae": float(arm_r16[i]) if has16 else None,
                "gripper16_mae": float(grip16[i]) if has16 else None,
                "active16_l1": float(active16[i]) if has_active else None,
                "delta16_l1": float(delta16[i]) if has_motion else None,
                "motion16_mean": float(motion_mean[i]) if has_motion else None,
                "active16_fraction": float(active_frac[i]) if has_motion else None,
            }
        )
        event_row = {}
        for g, name in enumerate(("left", "right")):
            event_row[name] = _event_counts(target_open[i, :, g], pred_open[i, :, g], mask_np[i])
        events.append(event_row)
        # dominant-arm agreement: only clear dominance windows (>=0.05 rad mean displacement gap)
        # convert normalized displacement back approximately by raw target/pred arm values already in rad
        t_mag = (target_arm[i] - q_arm[i].unsqueeze(0)).abs()[mask16[i]].mean(dim=(0, 1)).item()
        p_mag = (pred_arm[i] - q_arm[i].unsqueeze(0)).abs()[mask16[i]].mean(dim=(0, 1)).item()
        target_left = (target_arm[i, :, :6] - q_arm[i, :6].unsqueeze(0)).abs()[mask16[i]].mean(dim=(0, 1)).item()
        target_right = (target_arm[i, :, 6:] - q_arm[i, 6:].unsqueeze(0)).abs()[mask16[i]].mean(dim=(0, 1)).item()
        pred_left = (pred_arm[i, :, :6] - q_arm[i, :6].unsqueeze(0)).abs()[mask16[i]].mean(dim=(0, 1)).item()
        pred_right = (pred_arm[i, :, 6:] - q_arm[i, 6:].unsqueeze(0)).abs()[mask16[i]].mean(dim=(0, 1)).item()
        valid_dom = has16 and abs(target_left - target_right) > 0.05
        doms.append(
            (
                bool(valid_dom),
                bool(valid_dom and ((target_left > target_right) == (pred_left > pred_right))),
            )
        )
    return values, events, doms


def evaluate_variant(
    variant: str,
    checkpoint: Path,
    *,
    splits: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    val_stride: int,
    blind_stride: int,
    verify: int,
) -> dict[str, Any]:
    policy, payload = load_v2_checkpoint(checkpoint, device=device)
    policy.eval()
    base_config = __import__("omegaconf").OmegaConf.create(payload["config"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    result: dict[str, Any] = {
        "variant": variant,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "action_representation": getattr(policy, "action_representation", "absolute"),
        "split_scope": {"val_stride": val_stride, "blind_stride": blind_stride},
        "splits": {},
    }
    # Blind dataset is also the cross-task source for val (val has one task).
    blind_dataset = make_v2_dataset(evaluation_config(base_config, "blind"))
    blind_samples = _collect_samples(blind_dataset, stride=blind_stride)
    blind_source = blind_samples["source"]
    for split in splits:
        stride = blind_stride if split == "blind" else val_stride
        if split == "blind":
            samples = blind_samples
        else:
            dataset = make_v2_dataset(evaluation_config(base_config, split))
            samples = _collect_samples(dataset, stride=stride)
        split_config = evaluation_config(base_config, split)
        tasks = list(split_config.evaluation[split].tasks)
        base = samples["base"]
        tensors = _sample_tensors(samples, base)
        print(
            f"[visual] {variant} {split}: {len(samples['rows'])} frames, tasks={tasks}",
            flush=True,
        )
        robot, history = _encode_state_history(policy, tensors, device)
        sem = _semantic_tokens(policy, device)
        source: FrameSource = samples["source"]
        alt_source = blind_source if len(tasks) <= 1 else None
        mapping = _alt_mapping(split, tasks, samples, alt_source)
        probe_frame = source.read(0, 0)
        gray = torch.full_like(probe_frame, 128)
        initial_cache: dict[int, torch.Tensor] = {}

        # verify cached visual path against policy.predict on first N samples
        verify_info = None
        if verify > 0:
            n_verify = min(verify, len(samples["rows"]))
            raw = torch.stack(
                [mapping["V0_correct"][i][0].read(mapping["V0_correct"][i][1], mapping["V0_correct"][i][2]) for i in range(n_verify)]
            )
            visual = _encode_visual(policy, raw, sem, use_bf16)
            joint = torch.cat([visual, robot[:n_verify], history[:n_verify]], dim=-1)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                cached_action = policy.action_parts(joint, tensors["qpos"][:n_verify].to(device))["action"].float()
                processed = prepare_siglip_batch(policy.backbone, raw)
                out = policy.predict(
                    pixel_values=processed["pixel_values"],
                    state=tensors["state"][:n_verify].to(device),
                    phrase_embeddings=torch.zeros(
                        n_verify, 3, policy.backbone.text_dim, device=device
                    ),
                    previous_action=tensors["previous"][:n_verify].to(device),
                    previous_action_mask=tensors["previous_mask"][:n_verify].to(device),
                    current_qpos=tensors["qpos"][:n_verify].to(device),
                )
                ref_action = out["action"].float()
            verify_info = {
                "samples": n_verify,
                "max_abs_diff": float((cached_action - ref_action).abs().max()),
                "mean_abs_diff": float((cached_action - ref_action).abs().mean()),
            }
            print(f"[visual] verify {variant} {split}: {verify_info}", flush=True)
        split_result: dict[str, Any] = {
            "tasks": tasks,
            "frames": len(samples["rows"]),
            "stride": stride,
            "verification": verify_info,
            "conditions": {},
        }
        buckets = {task: {condition: _empty_metric_bucket() for condition in CONDITIONS} for task in tasks}
        n = len(samples["rows"])
        for ci, condition in enumerate(CONDITIONS):
            started = time.perf_counter()
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                if condition == "V1_gray":
                    # gray is [cameras=1, 3, H, W]; add the batch dimension.
                    raw_frames = gray.unsqueeze(0).expand(end - start, -1, -1, -1, -1).clone()
                else:
                    frames = []
                    for i in range(start, end):
                        alt = mapping[condition][i]
                        if condition == "V5_fixed_initial":
                            ep_id = alt[1]
                            if ep_id not in initial_cache:
                                initial_cache[ep_id] = alt[0].read(ep_id, 0)
                            frames.append(initial_cache[ep_id])
                        else:
                            frames.append(alt[0].read(alt[1], alt[2]))
                    raw_frames = torch.stack(frames)
                visual = _encode_visual(policy, raw_frames, sem, use_bf16)
                joint = torch.cat([visual, robot[start:end], history[start:end]], dim=-1)
                with torch.inference_mode(), torch.amp.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=use_bf16
                ):
                    pred_norm = policy.action_parts(
                        joint, tensors["qpos"][start:end].to(device)
                    )["action"].float()
                values, events, doms = _frame_values(
                    pred_norm.cpu(),
                    tensors["target"][start:end],
                    tensors["mask"][start:end],
                    tensors["previous"][start:end],
                    tensors["previous_mask"][start:end],
                    policy,
                    tensors["qpos"][start:end],
                )
                for j, row in enumerate(samples["rows"][start:end]):
                    _add_frame_metrics(
                        buckets[row["task"]][condition], values[j], events[j], doms[j]
                    )
            elapsed = time.perf_counter() - started
            by_task = {
                task: _finalize_bucket(buckets[task][condition]) for task in tasks
            }
            # frame-weighted overall = pooled sums/counts across tasks
            pooled: dict[str, Any] = {}
            sums: dict[str, float] = {}
            counts: dict[str, int] = {}
            text = {name: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "timing_abs": 0.0, "matched": 0.0} for name in ("left", "right")}
            dom_correct = 0
            dom_count = 0
            total_frames = 0
            for task in tasks:
                b = buckets[task][condition]
                total_frames += b["frames"]
                for key, value in b["sums"].items():
                    sums[key] = sums.get(key, 0.0) + value
                    counts[key] = counts.get(key, 0) + b["counts"][key]
                for name in ("left", "right"):
                    for key in ("tp", "fp", "fn", "timing_abs", "matched"):
                        text[name][key] += b["events"][name][key]
                dom_correct += b["arm_dom"]["correct"]
                dom_count += b["arm_dom"]["count"]
            overall_bucket = {
                "frames": total_frames,
                "sums": sums,
                "counts": counts,
                "events": text,
                "arm_dom": {"correct": dom_correct, "count": dom_count},
            }
            overall = _finalize_bucket(overall_bucket)
            task_means = {}
            for key in overall["metrics"]:
                vals = [
                    by_task[task]["metrics"].get(key)
                    for task in tasks
                    if by_task[task]["metrics"].get(key) is not None
                ]
                task_means[key] = float(np.mean(vals)) if vals else None
            split_result["conditions"][condition] = {
                "frames": total_frames,
                "elapsed_seconds": round(elapsed, 2),
                "frame_weighted": overall,
                "task_equal_metrics": task_means,
                "by_task": by_task,
            }
            print(
                f"[visual] {variant} {split} {condition}: frames={total_frames} elapsed={elapsed:.1f}s "
                f"exec16={overall['metrics'].get('exec16_l1'):.5f} "
                f"active={overall['metrics'].get('active16_l1')} eventF1={overall['gripper_events']['overall']['f1']}",
                flush=True,
            )
        # Relative change vs V0 for compact reporting
        v0 = split_result["conditions"]["V0_correct"]["frame_weighted"]["metrics"]
        for condition in CONDITIONS[1:]:
            m = split_result["conditions"][condition]["frame_weighted"]["metrics"]
            split_result["conditions"][condition]["relative_to_V0"] = {
                key: (100.0 * (m[key] - v0[key]) / v0[key] if key in m and key in v0 and v0[key] else None)
                for key in ("exec16_l1", "active16_l1", "delta16_l1", "prefix1_l1", "full32_l1", "gripper16_mae", "arm_left16_mae", "arm_right16_mae")
            }
        result["splits"][split] = split_result
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["B2_causal_relarm_no_language", "B3_causal_split_no_language"])
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--val_stride", type=int, default=1)
    parser.add_argument("--blind_stride", type=int, default=2)
    parser.add_argument("--verify", type=int, default=8)
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v22/p0/visual_counterfactual.json",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    payload: dict[str, Any] = {
        "probe": "V2.2 P0.1 visual counterfactual",
        "conditions": list(CONDITIONS),
        "protocol": "raw causal checkpoints; state/history/targets fixed; only current RGB replaced; frames with valid Exec16 only",
        "variants": {},
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for variant in args.variants:
        checkpoint = Path(args.save_dir) / variant / "best.pt"
        if not checkpoint.exists():
            print(f"[visual] skip {variant}: {checkpoint} missing", flush=True)
            continue
        payload["variants"][variant] = evaluate_variant(
            variant,
            checkpoint,
            splits=tuple(args.splits),
            device=device,
            batch_size=args.batch_size,
            val_stride=args.val_stride,
            blind_stride=args.blind_stride,
            verify=args.verify,
        )
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[visual] wrote partial {output}", flush=True)
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
