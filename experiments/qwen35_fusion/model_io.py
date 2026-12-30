"""Load the public Roll-JEPA policy and its checkpoint without changing it."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf

from models.policy import create_jepa_model
from utils.training import validate_proprio_mode


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def file_sha256(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def inspect_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Not a Roll-JEPA training checkpoint")
    return checkpoint


def load_base_model(
    config_path: str | Path,
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    norm_stats_path: str | Path | None = None,
) -> tuple[Any, torch.nn.Module, dict[str, Any]]:
    """Instantiate ``CNNBPTTPolicy`` and load all weights strictly."""
    config = OmegaConf.load(config_path)
    if norm_stats_path is not None:
        config.dataset.norm_stats_path = str(norm_stats_path)
    stats_path = Path(config.dataset.norm_stats_path).expanduser()
    if not stats_path.is_absolute() and not stats_path.exists():
        candidate = PROJECT_ROOT / stats_path
        if candidate.exists():
            config.dataset.norm_stats_path = str(candidate.resolve())
    # All backbone tensors come from the strict checkpoint load below, so never
    # download ImageNet initialization weights while reconstructing the model.
    config.model.vision_encoder.pretrained = False
    checkpoint = inspect_checkpoint(checkpoint_path)
    validate_proprio_mode(config, checkpoint)
    task_names = list(checkpoint["task_names"])
    model = create_jepa_model(
        config, task_names, config.dataset.norm_stats_path
    )
    missing, unexpected = model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    model.to(device=device, dtype=torch.float32)
    model.eval()
    return config, model, checkpoint


__all__ = ["file_sha256", "inspect_checkpoint", "load_base_model"]
