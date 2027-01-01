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


class PreviousActionEncoder(nn.Module):
    """Encode the previous executed action plus a no-history flag.

    ``normalized_action`` uses the same train-split normalization as action
    targets.  At an episode start there is no previous command, so the action
    vector is zeroed and the flag is 0; the encoder can therefore learn a
    distinct start-of-episode embedding instead of treating zero as a real
    action.  No action is ever read from the current or future target.
    """

    def __init__(
        self,
        *,
        action_dim: int = 14,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(action_dim, embed_dim, hidden_dim) <= 0:
            raise ValueError("action_dim, embed_dim and hidden_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.action_dim = int(action_dim)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)
        # Concatenate the normalized 14-D command and one validity scalar.
        self.encoder = nn.Sequential(
            nn.Linear(self.action_dim + 1, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
        )

    @property
    def output_dim(self) -> int:
        return self.embed_dim

    def forward(
        self,
        normalized_action: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if normalized_action.ndim != 2 or normalized_action.shape[1] != self.action_dim:
            raise ValueError(
                f"Expected previous_action [B, {self.action_dim}], got "
                f"{tuple(normalized_action.shape)}"
            )
        batch = normalized_action.shape[0]
        if mask is None:
            mask = torch.ones(batch, dtype=torch.bool, device=normalized_action.device)
        mask = mask.to(device=normalized_action.device, dtype=torch.bool)
        if mask.ndim != 1 or mask.shape[0] != batch:
            raise ValueError(f"Expected previous_action_mask [B], got {tuple(mask.shape)}")
        valid = mask.to(dtype=normalized_action.dtype).unsqueeze(-1)
        features = torch.cat(
            [normalized_action.float() * valid, valid], dim=-1
        )
        return self.encoder(features)


__all__ = ["BimanualStateEncoder", "PreviousActionEncoder"]
