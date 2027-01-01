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


__all__ = ["action_chunk_loss", "jepa_world_loss"]
