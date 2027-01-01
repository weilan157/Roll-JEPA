"""Offline evaluation metrics and split helpers for Roll-JEPA V2.

The first V2 release has no closed-loop RoboTwin simulator in this workspace, so
these metrics measure held-out next-action prediction, action chunk quality and
latent dynamics on real held-out demonstrations.  They are not success rates.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping

import torch
import torch.nn.functional as F

ARM_DIMS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
GRIPPER_DIMS = (6, 13)

_ACTION_ACC_KEYS = (
    "frames",
    "valid_frames",
    "valid_steps",
    "weighted_l1_sum",
    "unweighted_l1_sum",
    "raw_error_sum",
    "raw_count",
    "arm_error_sum",
    "arm_count",
    "gripper_error_sum",
    "gripper_count",
    "gripper_correct",
    "gripper_total",
)


def _new_action_acc() -> dict[str, Any]:
    acc: dict[str, Any] = {key: 0 for key in _ACTION_ACC_KEYS}
    acc["pred_dim_sum"] = None
    acc["pred_dim_sq"] = None
    acc["target_dim_sum"] = None
    acc["target_dim_sq"] = None
    acc["step_error_sum"] = None
    acc["step_count"] = None
    return acc


def _batch_action_stats(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    policy: Any,
    gripper_loss_weight: float,
) -> dict[str, Any]:
    """Compute additive per-batch action statistics in raw and normalized units."""
    mask = mask.to(device=prediction.device, dtype=torch.bool)
    prediction = prediction.detach().float()
    target = target.detach().float()
    batch, steps, dim = prediction.shape
    valid_steps = mask.sum()
    valid_frames = mask.any(dim=1).sum()

    # Action-head outputs and targets for the normalized losses both live in
    # the policy's normalized action space; only the raw target needs scaling.
    normalized_prediction = prediction.detach().float()
    normalized_target = policy.normalize_action(target).float()
    weights = torch.ones(dim, device=prediction.device, dtype=torch.float32)
    if dim != 14:
        raise ValueError("RoboTwin action metrics expect 14D actions")
    weights[list(GRIPPER_DIMS)] = float(gripper_loss_weight)
    normalized_error = (normalized_prediction - normalized_target).abs()
    weighted_step = (normalized_error * weights).sum(dim=-1) / weights.sum()
    unweighted_step = normalized_error.mean(dim=-1)
    step_denominator = mask.sum(dim=1).clamp_min(1).float()
    weighted_sum = ((weighted_step * mask).sum(dim=1) / step_denominator).sum()
    unweighted_sum = ((unweighted_step * mask).sum(dim=1) / step_denominator).sum()

    raw_prediction = policy.denormalize_action(prediction.detach()).float()
    raw_target = target.detach().float()
    error = (raw_prediction - raw_target).abs()
    mask_f = mask.unsqueeze(-1).float()
    masked_error = error * mask_f
    arm_error_sum = masked_error[..., list(ARM_DIMS)].sum()
    gripper_error_sum = masked_error[..., list(GRIPPER_DIMS)].sum()

    gripper_pred_open = raw_prediction[..., list(GRIPPER_DIMS)] >= 0.5
    gripper_target_open = raw_target[..., list(GRIPPER_DIMS)] >= 0.5
    gripper_correct = (
        (gripper_pred_open == gripper_target_open).float() * mask_f
    ).sum()

    pred_dim_sum = (raw_prediction * mask_f).sum(dim=(0, 1))
    pred_dim_sq = (raw_prediction.pow(2) * mask_f).sum(dim=(0, 1))
    target_dim_sum = (raw_target * mask_f).sum(dim=(0, 1))
    target_dim_sq = (raw_target.pow(2) * mask_f).sum(dim=(0, 1))
    step_error_sum = masked_error.sum(dim=0)
    step_count = mask.sum(dim=0).float()

    return {
        "frames": int(batch),
        "valid_frames": int(valid_frames.item()),
        "valid_steps": float(valid_steps.item()),
        "weighted_l1_sum": float(weighted_sum.item()),
        "unweighted_l1_sum": float(unweighted_sum.item()),
        "raw_error_sum": float(masked_error.sum().item()),
        "raw_count": float(valid_steps.item()) * dim,
        "arm_error_sum": float(arm_error_sum.item()),
        "arm_count": float(valid_steps.item()) * len(ARM_DIMS),
        "gripper_error_sum": float(gripper_error_sum.item()),
        "gripper_count": float(valid_steps.item()) * len(GRIPPER_DIMS),
        "gripper_correct": float(gripper_correct.item()),
        "gripper_total": float(valid_steps.item()) * len(GRIPPER_DIMS),
        "pred_dim_sum": pred_dim_sum.cpu(),
        "pred_dim_sq": pred_dim_sq.cpu(),
        "target_dim_sum": target_dim_sum.cpu(),
        "target_dim_sq": target_dim_sq.cpu(),
        "step_error_sum": step_error_sum.cpu(),
        "step_count": step_count.cpu(),
    }


def _accumulate_action(acc: dict[str, Any], stats: Mapping[str, Any]) -> None:
    for key in _ACTION_ACC_KEYS:
        acc[key] += stats[key]
    for key in ("pred_dim_sum", "pred_dim_sq", "target_dim_sum", "target_dim_sq"):
        acc[key] = stats[key] if acc[key] is None else acc[key] + stats[key]
    for key in ("step_error_sum", "step_count"):
        acc[key] = stats[key] if acc[key] is None else acc[key] + stats[key]


def _finalize_action(acc: dict[str, Any], *, include_by_step: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {
        "frames": int(acc["frames"]),
        "valid_frames": int(acc["valid_frames"]),
        "valid_action_steps": int(acc["valid_steps"]),
        "action_normalized_weighted_l1": acc["weighted_l1_sum"] / max(acc["valid_frames"], 1),
        "action_normalized_l1": acc["unweighted_l1_sum"] / max(acc["valid_frames"], 1),
        "action_raw_mae": acc["raw_error_sum"] / max(acc["raw_count"], 1.0),
        "action_arm_mae": acc["arm_error_sum"] / max(acc["arm_count"], 1.0),
        "action_gripper_mae": acc["gripper_error_sum"] / max(acc["gripper_count"], 1.0),
        "gripper_accuracy": acc["gripper_correct"] / max(acc["gripper_total"], 1.0),
        "pred_action_std": None,
        "target_action_std": None,
    }
    if acc["pred_dim_sum"] is not None and acc["valid_steps"] > 0:
        count = float(acc["valid_steps"])
        pred_mean = acc["pred_dim_sum"] / count
        target_mean = acc["target_dim_sum"] / count
        pred_std = (acc["pred_dim_sq"] / count - pred_mean.pow(2)).clamp_min(0).sqrt()
        target_std = (acc["target_dim_sq"] / count - target_mean.pow(2)).clamp_min(0).sqrt()
        result["pred_action_std"] = float(pred_std.mean().item())
        result["target_action_std"] = float(target_std.mean().item())
    if include_by_step and acc["step_error_sum"] is not None:
        counts = acc["step_count"].clamp_min(1.0)
        per_step = acc["step_error_sum"].sum(dim=-1) / (counts * acc["step_error_sum"].shape[-1])
        result["mae_by_step"] = [float(value) for value in per_step.tolist()]
    return result


def evaluation_config(base_config: Any, split: str):
    """Return a dataset-only config copy for ``evaluation.<split>``.

    Model settings and normalization bounds stay attached to the checkpoint's
    training config; only the dataset view is swapped to the requested split.
    """
    from omegaconf import OmegaConf

    if OmegaConf.is_config(base_config):
        config = OmegaConf.create(OmegaConf.to_container(base_config, resolve=True))
    else:
        config = OmegaConf.create(base_config)
    section = config.get("evaluation", None)
    if section is None or split not in section:
        raise KeyError(
            f"Config has no evaluation.{split} split. Add a dataset spec under evaluation."
        )
    spec = section[split]
    evaluation_only = {
        "tasks", "notes", "name", "batch_size", "num_workers", "max_batches",
    }
    for key, value in spec.items():
        if key in evaluation_only:
            continue
        if value is None:
            continue
        OmegaConf.update(config, f"dataset.{key}", value, merge=False)
    tasks = spec.get("tasks", None)
    if tasks is not None:
        OmegaConf.update(config, "dataset.include_tasks", list(tasks), merge=False)
    return config


@torch.inference_mode()
def evaluate_policy(
    policy: Any,
    loader: Any,
    config: Any,
    device: str | torch.device,
    *,
    use_bf16: bool | None = None,
    max_batches: int = 0,
) -> dict[str, Any]:
    """Evaluate action and JEPA losses on a dataloader without gradients.

    Returns offline next-action / latent-prediction metrics.  No closed-loop
    RoboTwin success rate is implied by these numbers.
    """
    from .train_v2 import prepare_batch

    device = torch.device(device)
    if use_bf16 is None:
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    was_training = policy.training
    policy.eval()
    action_acc = _new_action_acc()
    next_acc: dict[str, Any] | None = None
    jepa_mse_sum = 0.0
    jepa_cos_sum = 0.0
    jepa_frames = 0
    batches = 0
    try:
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            inputs = prepare_batch(batch, policy, config, device)
            with torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=bool(use_bf16)
            ):
                output = policy(**inputs)

            stats = _batch_action_stats(
                output["action"],
                inputs["action_sequence"],
                inputs["action_mask"],
                policy,
                policy.gripper_loss_weight,
            )
            _accumulate_action(action_acc, stats)

            if (
                output.get("next_action") is not None
                and inputs.get("next_action_sequence") is not None
            ):
                if next_acc is None:
                    next_acc = _new_action_acc()
                _accumulate_action(
                    next_acc,
                    _batch_action_stats(
                        output["next_action"],
                        inputs["next_action_sequence"],
                        inputs["next_action_mask"],
                        policy,
                        policy.gripper_loss_weight,
                    ),
                )

            predictions = output.get("jepa_predictions")
            future_world = output.get("future_world")
            if predictions is not None and future_world is not None and 32 in predictions:
                future_mask = inputs.get("future_observation_mask")
                if future_mask is None:
                    future_mask = torch.ones(
                        future_world.shape[0], dtype=torch.bool, device=future_world.device
                    )
                future_mask = future_mask.to(device=future_world.device, dtype=torch.bool)
                if future_mask.any():
                    prediction = predictions[32].detach().float()
                    target = future_world.detach().float()
                    mse = (prediction - target).pow(2).mean(dim=-1)
                    cosine = F.cosine_similarity(prediction, target, dim=-1)
                    count = float(future_mask.sum().item())
                    jepa_mse_sum += float((mse * future_mask).sum().item())
                    jepa_cos_sum += float((cosine * future_mask).sum().item())
                    jepa_frames += int(count)
            batches += 1
    finally:
        policy.train(was_training)

    action_metrics = _finalize_action(action_acc)
    result: dict[str, Any] = {
        "batches": batches,
        "metric_scope": "offline_demonstration_prediction",
        **{k: v for k, v in action_metrics.items() if k != "mae_by_step"},
        "mae_by_step": action_metrics.get("mae_by_step"),
    }
    if next_acc is not None:
        next_metrics = _finalize_action(next_acc, include_by_step=False)
        result["next_action"] = {
            "frames": next_metrics["frames"],
            "valid_frames": next_metrics["valid_frames"],
            "valid_action_steps": next_metrics["valid_action_steps"],
            "normalized_weighted_l1": next_metrics["action_normalized_weighted_l1"],
            "normalized_l1": next_metrics["action_normalized_l1"],
            "raw_mae": next_metrics["action_raw_mae"],
            "arm_mae": next_metrics["action_arm_mae"],
            "gripper_mae": next_metrics["action_gripper_mae"],
            "gripper_accuracy": next_metrics["gripper_accuracy"],
        }
    else:
        result["next_action"] = None
    if jepa_frames > 0:
        result["jepa"] = {
            "valid_frames": jepa_frames,
            "mse": jepa_mse_sum / jepa_frames,
            "cosine": jepa_cos_sum / jepa_frames,
        }
    else:
        result["jepa"] = None
    return result


__all__ = ["evaluate_policy", "evaluation_config"]
