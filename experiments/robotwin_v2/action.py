"""Full-trainable bimanual action head for Roll-JEPA V2."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class BimanualActionHead(nn.Module):
    """Map the joint latent to a 32 x 14 joint-position action chunk."""

    def __init__(
        self,
        *,
        input_dim: int = 1792,
        hidden_dims: Sequence[int] = (1024, 1024, 1024, 1024),
        action_chunk_size: int = 32,
        action_dim: int = 14,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or action_chunk_size <= 0 or action_dim <= 0:
            raise ValueError("input_dim, action_chunk_size and action_dim must be positive")
        if not hidden_dims or any(int(dim) <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.input_dim = int(input_dim)
        self.action_chunk_size = int(action_chunk_size)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        layers: list[nn.Module] = []
        current = self.input_dim
        for hidden in self.hidden_dims:
            layers.extend(
                [
                    nn.LayerNorm(current),
                    nn.Linear(current, hidden),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            current = hidden
        layers.extend([nn.LayerNorm(current), nn.Linear(current, self.action_chunk_size * self.action_dim)])
        self.net = nn.Sequential(*layers)

    def forward(self, joint_latent: torch.Tensor) -> torch.Tensor:
        if joint_latent.ndim != 2 or joint_latent.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected joint_latent [B, {self.input_dim}], got {tuple(joint_latent.shape)}"
            )
        return self.net(joint_latent).reshape(
            joint_latent.shape[0], self.action_chunk_size, self.action_dim
        )

    @property
    def output_dim(self) -> int:
        return self.action_chunk_size * self.action_dim


__all__ = ["BimanualActionHead"]
