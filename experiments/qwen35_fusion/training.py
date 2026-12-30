"""Offline training utilities for the Qwen3.5 structured-condition interface."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.losses import action_regression_loss, feature_regression_loss

from .interface import StructuredConditionEncoder, create_condition_encoder
from .schema import SCHEMA_VERSION, StructuredCondition


FUSION_INTERFACE_FORMAT = "roll_jepa_qwen35_fusion_interface"
FUSION_CHECKPOINT_FORMAT = "roll_jepa_qwen35_fusion"
FUSION_VERSION = 1

# Base-model module prefixes trained in each action-supervised mode. The visual
# backbone is frozen in every mode. Modes without an "interface" prefix keep the
# condition encoder frozen (adapter/action-only ablations).
TRAINABLE_GROUPS: dict[str, tuple[str, ...] | None] = {
    "adapter": (
        "online_encoder.adapter",
    ),
    "action": (
        "action_mlp", "action_output_norm", "action_output",
    ),
    "adapter_action": (
        "action_mlp", "action_output_norm", "action_output",
        "online_encoder.adapter",
    ),
    "interface": (),
    "interface_adapter": (
        "online_encoder.adapter",
    ),
    "interface_action": (
        "action_mlp", "action_output_norm", "action_output",
    ),
    "interface_adapter_action": (
        "action_mlp", "action_output_norm", "action_output",
        "online_encoder.adapter",
    ),
    "interface_heads": (
        "action_mlp", "action_output_norm", "action_output",
        "online_encoder.adapter", "future_feature_mlp",
        "future_feature_output_norm", "future_feature_output",
        "future_action_projection", "task_projection",
    ),
    "interface_all": None,
}

BASE_ONLY_MODES = frozenset({"adapter", "action", "adapter_action"})


def select_trainable_parameters(
    model: torch.nn.Module,
    encoder: StructuredConditionEncoder,
    mode: str,
) -> list[torch.nn.Parameter]:
    """Freeze everything else and return the parameters to optimize."""
    if mode not in TRAINABLE_GROUPS:
        raise ValueError(f"Unknown trainable mode {mode!r}; choose from {list(TRAINABLE_GROUPS)}")
    prefixes = TRAINABLE_GROUPS[mode]
    train_interface = mode not in BASE_ONLY_MODES
    for parameter in encoder.parameters():
        parameter.requires_grad_(train_interface)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if prefixes is None:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    else:
        for name, parameter in model.named_parameters():
            if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
                parameter.requires_grad_(True)
    return [
        parameter
        for parameter in list(encoder.parameters()) + list(model.parameters())
        if parameter.requires_grad
    ]


@torch.no_grad()
def _distillation_targets(
    model: torch.nn.Module, task_names: Sequence[str]
) -> tuple[torch.Tensor, torch.Tensor]:
    model_names = list(model.task_names)
    missing = [name for name in task_names if name not in model_names]
    if missing:
        raise KeyError(f"Tasks not present in base checkpoint: {missing[:5]}")
    indices = [model_names.index(name) for name in task_names]
    target_embedding = model.task_embedding.weight.detach()[indices].float()
    weight = model.task_projection.weight.detach().float().to(target_embedding.device)
    bias = model.task_projection.bias.detach().float().to(target_embedding.device)
    target_feature = F.linear(target_embedding, weight, bias)
    return target_embedding, target_feature


def _distillation_metrics(
    predictions: torch.Tensor, targets: torch.Tensor
) -> dict[str, float]:
    return {
        "mse": float(F.mse_loss(predictions, targets).detach().cpu()),
        "cosine": float(
            F.cosine_similarity(predictions, targets, dim=-1).mean().detach().cpu()
        ),
    }


def distill_interface(
    model: torch.nn.Module,
    encoder: StructuredConditionEncoder,
    labels: Mapping[str, StructuredCondition],
    task_names: Sequence[str],
    *,
    steps: int = 1200,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    feature_loss_weight: float = 1.0,
    device: str | torch.device | None = None,
    log_every: int = 0,
) -> dict[str, Any]:
    """Fit ``encoder(condition)`` to the base checkpoint's task embeddings.

    This needs no demonstrations. It gives every seen task a grounded condition
    representation before any action-head fine-tuning. The base policy is not
    modified and no gradient ever enters Qwen.
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    missing = [name for name in task_names if name not in labels]
    if missing:
        raise KeyError(f"Missing condition labels for tasks: {missing[:5]}")
    target_device = torch.device(device) if device is not None else encoder.device
    encoder.to(target_device)
    conditions = [labels[name] for name in task_names]

    target_embedding, target_feature = _distillation_targets(model, task_names)
    target_embedding = target_embedding.to(target_device)
    target_feature = target_feature.to(target_device)
    projection_weight = model.task_projection.weight.detach().float().to(target_device)
    projection_bias = model.task_projection.bias.detach().float().to(target_device)

    def forward_loss() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        predicted_embedding = encoder.forward_conditions(conditions, device=target_device)
        predicted_feature = F.linear(
            predicted_embedding, projection_weight, projection_bias
        )
        loss = F.mse_loss(predicted_embedding, target_embedding)
        loss = loss + feature_loss_weight * F.mse_loss(predicted_feature, target_feature)
        return loss, predicted_embedding, predicted_feature

    with torch.no_grad():
        initial_loss, initial_embedding, initial_feature = forward_loss()
        initial_metrics = {
            "embedding": _distillation_metrics(initial_embedding, target_embedding),
            "task_feature": _distillation_metrics(initial_feature, target_feature),
        }

    optimizer = torch.optim.AdamW(
        encoder.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr * 0.05
    )
    started = time.perf_counter()
    encoder.train()
    last_loss = initial_loss
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = forward_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_loss = loss.detach()
        if log_every and (step % log_every == 0 or step == 1 or step == steps):
            print(
                f"distill step={step}/{steps} loss={float(last_loss):.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )
    elapsed = time.perf_counter() - started
    encoder.eval()
    with torch.no_grad():
        final_loss, final_embedding, final_feature = forward_loss()
        final_metrics = {
            "embedding": _distillation_metrics(final_embedding, target_embedding),
            "task_feature": _distillation_metrics(final_feature, target_feature),
        }
    return {
        "steps": steps,
        "num_tasks": len(task_names),
        "trainable_parameters": sum(p.numel() for p in encoder.parameters()),
        "initial_loss": float(initial_loss.detach().cpu()),
        "final_loss": float(final_loss.detach().cpu()),
        "last_step_loss": float(last_loss.detach().cpu()),
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "seconds": elapsed,
        "feature_loss_weight": feature_loss_weight,
    }


def make_condition_table(
    encoder: StructuredConditionEncoder, conditions: Sequence[StructuredCondition]
) -> dict[str, torch.Tensor]:
    """Tensorize one condition per dataset task (CPU, matching task_id order)."""
    return encoder.vectorize_conditions(conditions)


def fusion_jepa_loss(
    model: torch.nn.Module,
    encoder: StructuredConditionEncoder,
    batch: Mapping[str, torch.Tensor],
    config: Any,
    condition_table: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Action-supervised loss with structured conditions replacing task IDs.

    ``condition_table`` holds one vectorized condition per dataset task. Each
    batch sample gathers its row using the dataset's ``task_id``. The parameters
    of Qwen are not part of this graph.
    """
    device = model.action_min.device
    if encoder.device != device:
        raise ValueError(
            f"Condition encoder is on {encoder.device} but Roll-JEPA is on {device}"
        )
    pixel_values = batch["pixel_values"].to(device, non_blocking=True)
    future_pixel_values = batch["future_pixel_values"].to(device, non_blocking=True)
    state = future_state = None
    if model.use_proprio:
        state = batch["state"].to(device, non_blocking=True)
        future_state = batch["future_state"].to(device, non_blocking=True)
    task_ids = batch["task_id"].to(device, non_blocking=True).long()
    num_rows = condition_table["field_ids"].shape[0]
    if task_ids.numel() and (int(task_ids.min()) < 0 or int(task_ids.max()) >= num_rows):
        raise IndexError(
            f"task_id outside condition table with {num_rows} rows: "
            f"{task_ids.tolist()}"
        )
    field_ids = condition_table["field_ids"].to(device)[task_ids]
    speed_features = condition_table["speed_features"].to(device)[task_ids]
    step_mask = condition_table["step_mask"].to(device)[task_ids]
    task_embedding = encoder(field_ids, speed_features, step_mask)

    actions = model.normalize_action(batch["action_sequence"].to(device))
    next_actions = model.normalize_action(batch["next_action_sequence"].to(device))
    features_t = model.encode(pixel_values)
    features_future = model.encode(future_pixel_values)
    predictions_t = model.predict(
        features_t, state, action_sequence=actions, task_embedding=task_embedding
    )
    next_action_prediction = model.predict_action(
        features_future, future_state, task_embedding=task_embedding
    )

    loss_type = config.training.action_loss
    use_action_mask = config.training.get("use_action_mask", True)
    gripper_weight = config.training.get("gripper_loss_weight", 1.0)
    current_action_loss = action_regression_loss(
        predictions_t["action"], actions, batch["action_mask"].to(device),
        loss_type, use_action_mask, gripper_weight,
    )
    next_action_loss = action_regression_loss(
        next_action_prediction, next_actions, batch["next_action_mask"].to(device),
        loss_type, use_action_mask, gripper_weight,
    )
    future_feature_loss = feature_regression_loss(
        predictions_t["future_features"],
        features_future,
        batch["future_observation_mask"].to(device),
        config.training.future_feature_loss,
    )
    total_loss = (
        current_action_loss
        + config.training.lambda_next_action * next_action_loss
        + config.training.lambda_future_feature * future_feature_loss
    )
    return total_loss, {
        "current_action_loss": current_action_loss.detach(),
        "next_action_loss": next_action_loss.detach(),
        "future_feature_loss": future_feature_loss.detach(),
    }


def save_interface_checkpoint(
    path: str | Path,
    encoder: StructuredConditionEncoder,
    *,
    task_names: Sequence[str],
    labels: Mapping[str, StructuredCondition],
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FUSION_INTERFACE_FORMAT,
        "version": FUSION_VERSION,
        "schema_version": SCHEMA_VERSION,
        "interface_config": encoder.config_dict(),
        "interface_state_dict": {
            key: value.detach().cpu() for key, value in encoder.state_dict().items()
        },
        "task_names": list(task_names),
        "labels": {
            name: (labels[name].to_dict() if isinstance(labels[name], StructuredCondition)
                   else labels[name])
            for name in task_names
        },
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, destination)
    return destination


def load_interface_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> tuple[StructuredConditionEncoder, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FUSION_INTERFACE_FORMAT:
        raise ValueError("Not a Roll-JEPA Qwen3.5 fusion interface checkpoint")
    if payload.get("version") != FUSION_VERSION:
        raise ValueError(f"Unsupported fusion interface version: {payload.get('version')}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Interface schema {payload.get('schema_version')!r} does not match "
            f"{SCHEMA_VERSION!r}"
        )
    encoder = create_condition_encoder(payload["interface_config"])
    missing, unexpected = encoder.load_state_dict(
        payload["interface_state_dict"], strict=True
    )
    if missing or unexpected:
        raise RuntimeError(
            f"Interface mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    return encoder.eval(), payload


def load_fusion_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    norm_stats_path: str | Path | None = None,
) -> tuple[Any, torch.nn.Module, StructuredConditionEncoder, dict[str, StructuredCondition], dict[str, Any]]:
    """Load a full fusion checkpoint (adapted Roll-JEPA weights + interface)."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FUSION_CHECKPOINT_FORMAT:
        raise ValueError("Not a Roll-JEPA Qwen3.5 fusion checkpoint")
    if payload.get("version") != FUSION_VERSION:
        raise ValueError(f"Unsupported fusion checkpoint version: {payload.get('version')}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema {payload.get('schema_version')!r} does not match "
            f"{SCHEMA_VERSION!r}"
        )
    config = OmegaConf.create(payload["base_config"])
    if norm_stats_path is not None:
        config.dataset.norm_stats_path = str(norm_stats_path)
    stats_path = Path(config.dataset.norm_stats_path).expanduser()
    if not stats_path.is_absolute() and not stats_path.exists():
        candidate = Path(__file__).resolve().parents[2] / stats_path
        if candidate.exists():
            config.dataset.norm_stats_path = str(candidate.resolve())
    config.model.vision_encoder.pretrained = False
    from models.policy import create_jepa_model

    task_names = list(payload.get("base_task_names") or payload["task_names"])
    model = create_jepa_model(config, task_names, config.dataset.norm_stats_path)
    missing, unexpected = model.load_state_dict(
        payload["base_model_state_dict"], strict=True
    )
    if missing or unexpected:
        raise RuntimeError(
            f"Base model mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    model.to(device=map_location, dtype=torch.float32).eval()
    encoder = create_condition_encoder(payload["interface_config"])
    missing, unexpected = encoder.load_state_dict(payload["interface_state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Interface mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    encoder.to(device=map_location, dtype=torch.float32).eval()
    labels = {
        name: StructuredCondition.from_dict(entry)
        for name, entry in payload["labels"].items()
    }
    return config, model, encoder, labels, payload


def save_fusion_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    encoder: StructuredConditionEncoder,
    config: Any,
    *,
    task_names: Sequence[str],
    labels: Mapping[str, StructuredCondition],
    base_checkpoint_sha256: str,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save base weights plus the trained interface after action fine-tuning."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FUSION_CHECKPOINT_FORMAT,
        "version": FUSION_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_checkpoint_sha256": base_checkpoint_sha256,
        "base_config": OmegaConf.to_container(config, resolve=True),
        "base_model_state_dict": model.state_dict(),
        "base_task_names": list(model.task_names),
        "interface_config": encoder.config_dict(),
        "interface_state_dict": encoder.state_dict(),
        "task_names": list(task_names),
        "labels": {name: labels[name].to_dict() for name in task_names},
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, destination)
    return destination


__all__ = [
    "FUSION_CHECKPOINT_FORMAT",
    "FUSION_INTERFACE_FORMAT",
    "BASE_ONLY_MODES",
    "TRAINABLE_GROUPS",
    "distill_interface",
    "fusion_jepa_loss",
    "load_fusion_checkpoint",
    "load_interface_checkpoint",
    "make_condition_table",
    "save_fusion_checkpoint",
    "save_interface_checkpoint",
    "select_trainable_parameters",
]
