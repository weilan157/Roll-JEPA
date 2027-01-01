"""Action-conditioned latent dynamics model (JEPA) for Roll-JEPA V2.

World latent = ``[scene_token, bimanual_state]``.  The 32-step action chunk is
split into four 8-step groups; each group is encoded to a 384-d action token and
used to advance the latent by one step.  Predictions can be read at one or more
horizons (multiples of 8) for multi-time-scale JEPA supervision.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn


class ActionGroupEncoder(nn.Module):
    def __init__(
        self,
        *,
        action_dim: int = 14,
        group_size: int = 8,
        num_groups: int = 4,
        embed_dim: int = 384,
        hidden_dim: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(action_dim, group_size, num_groups, embed_dim, hidden_dim) <= 0:
            raise ValueError("action_dim, group_size, num_groups and dims must be positive")
        self.action_dim = int(action_dim)
        self.group_size = int(group_size)
        self.num_groups = int(num_groups)
        self.embed_dim = int(embed_dim)
        self.group_dim = self.group_size * self.action_dim
        self.norm = nn.LayerNorm(self.group_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.group_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.position_embedding = nn.Embedding(self.num_groups, self.embed_dim)

    @property
    def max_horizon(self) -> int:
        return self.num_groups * self.group_size

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        expected = self.max_horizon
        if actions.ndim != 3 or actions.shape[1] != expected or actions.shape[2] != self.action_dim:
            raise ValueError(
                f"Expected actions [B, {expected}, {self.action_dim}], got {tuple(actions.shape)}"
            )
        grouped = actions.reshape(
            actions.shape[0], self.num_groups, self.group_dim
        )
        tokens = self.mlp(self.norm(grouped))
        positions = self.position_embedding.weight.unsqueeze(0)
        return tokens + positions


class DynamicsPredictor(nn.Module):
    """Recurrent action-conditioned predictor over the JEPA world latent."""

    def __init__(
        self,
        *,
        world_dim: int = 640,
        action_dim: int = 14,
        group_size: int = 8,
        horizons: Sequence[int] = (32,),
        action_embed_dim: int = 384,
        hidden_dim: int = 1024,
        action_hidden_dim: int = 512,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if world_dim <= 0 or action_embed_dim <= 0 or hidden_dim <= 0:
            raise ValueError("world/action/hidden dimensions must be positive")
        horizons = tuple(int(horizon) for horizon in horizons)
        if not horizons:
            raise ValueError("horizons must not be empty")
        if any(horizon <= 0 for horizon in horizons):
            raise ValueError("horizons must be positive")
        if any(horizon % group_size != 0 for horizon in horizons):
            raise ValueError(f"All horizons must be multiples of group_size={group_size}")
        max_horizon = max(horizons)
        self.world_dim = int(world_dim)
        self.action_dim = int(action_dim)
        self.group_size = int(group_size)
        self.horizons = tuple(sorted(set(horizons)))
        self.max_horizon = max_horizon
        self.num_groups = max_horizon // self.group_size
        self.action_encoder = ActionGroupEncoder(
            action_dim=self.action_dim,
            group_size=self.group_size,
            num_groups=self.num_groups,
            embed_dim=action_embed_dim,
            hidden_dim=action_hidden_dim,
            dropout=dropout,
        )
        self.step_norm = nn.LayerNorm(self.world_dim + action_embed_dim)
        self.step_mlp = nn.Sequential(
            nn.Linear(self.world_dim + action_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, self.world_dim),
        )

    def forward(
        self,
        current_world: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        if current_world.ndim != 2 or current_world.shape[1] != self.world_dim:
            raise ValueError(
                f"Expected current_world [B, {self.world_dim}], got {tuple(current_world.shape)}"
            )
        if action_chunk.ndim != 3 or action_chunk.shape[2] != self.action_dim:
            raise ValueError(
                f"Expected action_chunk [B, T, {self.action_dim}], got {tuple(action_chunk.shape)}"
            )
        if action_chunk.shape[1] < self.max_horizon:
            raise ValueError(
                f"action_chunk needs at least {self.max_horizon} steps, got {action_chunk.shape[1]}"
            )
        if action_chunk.shape[0] != current_world.shape[0]:
            raise ValueError("current_world and action_chunk batch sizes differ")
        action_tokens = self.action_encoder(action_chunk[:, : self.max_horizon])
        latent = current_world
        predictions: dict[int, torch.Tensor] = {}
        for group_index in range(self.num_groups):
            step_input = torch.cat([latent, action_tokens[:, group_index]], dim=-1)
            latent = latent + self.step_mlp(self.step_norm(step_input))
            horizon = (group_index + 1) * self.group_size
            if horizon in self.horizons:
                predictions[horizon] = latent
        return predictions


__all__ = ["ActionGroupEncoder", "DynamicsPredictor"]
