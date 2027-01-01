"""Bimanual robot-state encoder for Roll-JEPA V2.

RoboTwin provides 8 values per arm: end-effector position (3), quaternion (4)
and gripper opening (1).  The left and right arms share encoder weights and are
disambiguated by an arm-identity embedding.  The encoded representation is
``[B, 2, embed_dim]`` / flattened ``[B, 2 * embed_dim]`` so a later dexterous-hand
variant can replace the input encoder or append hand state without changing the
policy input layout.
"""

from __future__ import annotations

import torch
from torch import nn


class BimanualStateEncoder(nn.Module):
    def __init__(
        self,
        *,
        per_arm_dim: int = 8,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(per_arm_dim, embed_dim, hidden_dim) <= 0:
            raise ValueError("per_arm_dim, embed_dim and hidden_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.per_arm_dim = int(per_arm_dim)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_arms = 2
        self.arm_embedding = nn.Embedding(self.num_arms, self.per_arm_dim)
        self.encoder = nn.Sequential(
            nn.LayerNorm(self.per_arm_dim),
            nn.Linear(self.per_arm_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )

    @property
    def output_dim(self) -> int:
        return self.num_arms * self.embed_dim

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        if state.ndim != 2 or state.shape[1] != self.num_arms * self.per_arm_dim:
            raise ValueError(
                f"Expected state [B, {self.num_arms * self.per_arm_dim}], got "
                f"{tuple(state.shape)}"
            )
        batch = state.shape[0]
        arms = state.reshape(batch, self.num_arms, self.per_arm_dim)
        identity = self.arm_embedding.weight.unsqueeze(0)  # [1, 2, state_dim]
        encoded = self.encoder(arms + identity)
        return {
            "per_arm": encoded,
            "flat": encoded.reshape(batch, self.output_dim),
        }


__all__ = ["BimanualStateEncoder"]
