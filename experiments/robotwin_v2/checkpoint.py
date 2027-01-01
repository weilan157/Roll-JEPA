"""Checkpoint I/O for Roll-JEPA V2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from .backbone import SigLIP2Backbone
from .policy import RollJEPAV2Policy, build_v2_policy

V2_CHECKPOINT_FORMAT = "roll_jepa_v2"
V2_CHECKPOINT_VERSION = 1


def _plain_config(config: Any) -> dict[str, Any]:
    if config is None:
        raise ValueError("config is required")
    if isinstance(config, Mapping):
        return dict(config)
    if hasattr(config, "items") and not hasattr(config, "to_container"):
        # e.g. OmegaConf DictConfig
        try:
            from omegaconf import OmegaConf

            return OmegaConf.to_container(config, resolve=True)
        except Exception:
            pass
    if hasattr(config, "to_container"):
        return config.to_container(resolve=True)
    raise TypeError(f"Unsupported config type: {type(config).__name__}")


def save_v2_checkpoint(
    path: str | Path,
    policy: RollJEPAV2Policy,
    config: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    epoch: int | None = None,
    global_step: int | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": V2_CHECKPOINT_FORMAT,
        "version": V2_CHECKPOINT_VERSION,
        "config": _plain_config(config),
        "metadata": dict(metadata or {}),
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": {
            key: value.detach().cpu() for key, value in policy.state_dict().items()
        },
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(payload, destination)
    return destination


def load_v2_checkpoint(
    path: str | Path,
    *,
    config: Any | None = None,
    backbone: SigLIP2Backbone | None = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> tuple[RollJEPAV2Policy, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != V2_CHECKPOINT_FORMAT:
        raise ValueError(f"Not a Roll-JEPA V2 checkpoint: {payload.get('format')!r}")
    if payload.get("version") != V2_CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported V2 checkpoint version: {payload.get('version')}")
    saved_config = payload.get("config")
    policy_config = config if config is not None else saved_config
    if policy_config is None:
        raise ValueError("Checkpoint has no config; pass config explicitly")
    policy = build_v2_policy(policy_config, backbone=backbone, device=device)
    policy.load_state_dict(payload["model_state_dict"], strict=strict)
    policy.eval()
    return policy, payload


__all__ = [
    "V2_CHECKPOINT_FORMAT",
    "V2_CHECKPOINT_VERSION",
    "load_v2_checkpoint",
    "save_v2_checkpoint",
]
