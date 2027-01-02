"""Losses for Roll-JEPA V2 training."""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn.functional as F


def _elementwise(prediction: torch.Tensor, target: torch.Tensor, loss_type: str) -> torch.Tensor:
    prediction = prediction.float()
    target = target.float()
    if loss_type == "l1":
        return F.l1_loss(prediction, target, reduction="none")
    if loss_type in ("l2", "mse"):
        return F.mse_loss(prediction, target, reduction="none")
    raise ValueError(f"Unsupported regression loss: {loss_type}")


def action_chunk_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    loss_type: str = "l1",
    use_action_mask: bool = True,
    gripper_loss_weight: float = 0.2,
) -> torch.Tensor:
    """Masked action loss with RoboTwin's two gripper coordinates down-weighted.

    Matches the existing RoboTwin recipe: gripper coordinates are indices 6 and
    13, weight 0.2, and the weighted sum is divided by the sum of weights.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
    weight = float(gripper_loss_weight)
    if not 0.0 <= weight < float("inf"):
        raise ValueError("gripper_loss_weight must be finite and non-negative")
    errors = _elementwise(prediction, target, loss_type)
    if weight == 1.0:
        per_step = errors.mean(dim=-1)
    else:
        if prediction.shape[-1] != 14:
            raise ValueError("Gripper weighting requires 14D RoboTwin actions")
        weights = prediction.new_ones(prediction.shape[-1], dtype=errors.dtype)
        weights[[6, 13]] = weight
        per_step = (errors * weights).sum(dim=-1) / weights.sum()
    if use_action_mask:
        mask = mask.to(device=per_step.device, dtype=per_step.dtype)
        if mask.shape != per_step.shape:
            raise ValueError(
                f"action mask shape {tuple(mask.shape)} does not match {tuple(per_step.shape)}"
            )
        return (per_step * mask).sum() / mask.sum().clamp_min(1.0)
    return per_step.mean()


def grouped_action_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    loss_type: str = "l1",
    use_action_mask: bool = True,
    gripper_loss_weight: float = 1.0,
    arm_dims: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12),
    gripper_dims: tuple[int, ...] = (6, 13),
) -> dict[str, torch.Tensor]:
    """Separate arm and gripper regression losses (A3.1 independent heads).

    ``L_arm`` is the masked mean L1 over the 12 arm coordinates and ``L_grip``
    the masked mean L1 over the 2 gripper coordinates; the returned ``loss`` is
    ``L_arm + gripper_loss_weight * L_grip``.  With the default weight 1.0 the
    gripper mean has a nominal 50% share at equal per-dimension errors.  This
    is a 6x per-dimension gripper/arm coefficient, i.e. 30x the relative
    gripper weight 0.2 of the shared weighted loss (whose nominal equal-error
    share is 2 * 0.2 / 12.4 = 3.23%).  "Share" here refers to the mean-based
    loss, not to 2/(12+2) of a summed 14-dimension loss.
    """
    if prediction.shape != target.shape:
        raise ValueError(
            f"prediction and target shapes differ: {tuple(prediction.shape)} vs {tuple(target.shape)}"
        )
    errors = _elementwise(prediction, target, loss_type)
    arm = errors[..., list(arm_dims)].mean(dim=-1)
    gripper = errors[..., list(gripper_dims)].mean(dim=-1)
    if use_action_mask:
        mask_f = mask.to(device=arm.device, dtype=arm.dtype)
        if mask_f.shape != arm.shape:
            raise ValueError(
                f"action mask shape {tuple(mask_f.shape)} does not match {tuple(arm.shape)}"
            )
        denom = mask_f.sum().clamp_min(1.0)
        arm_loss = (arm * mask_f).sum() / denom
        gripper_loss = (gripper * mask_f).sum() / denom
    else:
        arm_loss = arm.mean()
        gripper_loss = gripper.mean()
    return {
        "arm": arm_loss,
        "gripper": gripper_loss,
        "loss": arm_loss + float(gripper_loss_weight) * gripper_loss,
    }


def derive_gripper_events(
    target_raw: torch.Tensor,
    previous_raw: torch.Tensor,
    previous_mask: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive open/close event targets from raw gripper commands.

    The command is considered open when ``raw >= threshold`` (matches
    detailed_eval).  For chunk step ``k`` the previous state is the last
    executed command at ``k=0`` (``previous_raw``) and the target at ``k-1``
    otherwise.  At ``k=0`` without history the step is masked out.

    Returns ``(events, event_mask)`` where events are ordered
    ``[left_open, left_close, right_open, right_close]``.
    """
    if target_raw.ndim != 3 or target_raw.shape[-1] != 14:
        raise ValueError("target_raw must be [B, T, 14]")
    if previous_raw.shape != (target_raw.shape[0], 14):
        raise ValueError("previous_raw must be [B, 14]")
    batch, steps, _ = target_raw.shape
    device = target_raw.device
    target_open = target_raw[..., [6, 13]] >= float(threshold)
    previous_open = previous_raw[..., [6, 13]] >= float(threshold)
    prev_open = torch.cat([previous_open.unsqueeze(1), target_open[:, :-1]], dim=1)
    valid = action_mask.to(device=device, dtype=torch.bool)
    first_valid = previous_mask.to(device=device, dtype=torch.bool)
    valid = valid.clone()
    valid[:, 0] = valid[:, 0] & first_valid
    opened = (~prev_open) & target_open
    closed = prev_open & (~target_open)
    events = torch.stack(
        [opened[..., 0], closed[..., 0], opened[..., 1], closed[..., 1]], dim=-1
    ).float()
    return events, valid


def gripper_event_loss(
    logits: torch.Tensor,
    target_raw: torch.Tensor,
    previous_raw: torch.Tensor,
    previous_mask: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    threshold: float = 0.5,
    pos_weight: float = 20.0,
    event_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Masked BCE on open/close event logits (A3.1 B4 event supervision)."""
    if logits.ndim != 3 or logits.shape[-1] != 4:
        raise ValueError("event logits must be [B, T, 4]")
    events, valid = derive_gripper_events(
        target_raw,
        previous_raw,
        previous_mask,
        action_mask,
        threshold=threshold,
    )
    if logits.shape[:2] != events.shape[:2]:
        raise ValueError(
            f"event logits {tuple(logits.shape)} vs event targets {tuple(events.shape)}"
        )
    if event_mask is not None:
        valid = valid & event_mask.to(device=valid.device, dtype=torch.bool)
    positives = events[valid]
    count = float(valid.sum().item())
    positive_count = float(positives.sum().item()) if positives.numel() else 0.0
    if count == 0.0:
        zero = logits.sum() * 0.0
        return {"loss": zero, "positives": zero, "valid": zero}
    selected = logits[valid]
    weight = torch.tensor(float(pos_weight), device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(
        selected.float(), positives.float(), pos_weight=weight, reduction="mean"
    )
    return {
        "loss": bce,
        "positives": torch.tensor(positive_count, device=logits.device, dtype=torch.float32),
        "valid": torch.tensor(count, device=logits.device, dtype=torch.float32),
    }


def jepa_world_loss(
    predictions: Mapping[int, torch.Tensor],
    targets: Mapping[int, torch.Tensor],
    masks: Mapping[int, torch.Tensor] | torch.Tensor | None = None,
    *,
    loss_type: str = "mse",
) -> dict[str, torch.Tensor]:
    """Masked latent-prediction loss per horizon and averaged over horizons.

    ``targets`` is keyed by horizon; targets are detached by the caller (or
    here if not already) so the target encoder receives no gradient.  A single
    ``masks`` tensor is broadcast to every horizon, or pass a per-horizon map.
    """
    if not targets:
        raise ValueError("At least one JEPA target horizon is required")
    per_horizon: dict[str, torch.Tensor] = {}
    losses: list[torch.Tensor] = []
    for horizon, target in targets.items():
        if horizon not in predictions:
            raise KeyError(f"DynamicsPredictor did not produce horizon {horizon}")
        prediction = predictions[horizon]
        if prediction.shape != target.shape:
            raise ValueError(
                f"Horizon {horizon}: prediction {tuple(prediction.shape)} vs target {tuple(target.shape)}"
            )
        errors = _elementwise(prediction, target.detach(), loss_type).mean(dim=-1)
        if masks is None:
            loss = errors.mean()
        else:
            mask = masks[horizon] if isinstance(masks, Mapping) else masks
            mask = mask.to(device=errors.device, dtype=errors.dtype).reshape(-1)
            if mask.shape != errors.shape:
                raise ValueError(
                    f"Horizon {horizon}: mask shape {tuple(mask.shape)} vs {tuple(errors.shape)}"
                )
            loss = (errors * mask).sum() / mask.sum().clamp_min(1.0)
        per_horizon[f"horizon_{int(horizon)}"] = loss
        losses.append(loss)
    mean_loss = torch.stack(losses).mean()
    return {**per_horizon, "loss": mean_loss}


__all__ = [
    "action_chunk_loss",
    "derive_gripper_events",
    "gripper_event_loss",
    "grouped_action_loss",
    "jepa_world_loss",
]
