"""Bimanual action heads for Roll-JEPA V2 / V2.1 A3.

Default (``absolute`` + shared head) is the original 32 x 14 head.  A3 adds:

- ``representation="relative_arm"``: the 12 arm channels are predicted as a
  normalized delta relative to the measured start-of-block joint position and
  decoded back to absolute normalized positions inside the head; the 2 gripper
  channels remain absolute commands.
- ``split_gripper=True``: an independent gripper MLP produces the 32 x 2
  gripper commands, optionally together with 32 x 4 open/close event logits
  ordered ``[left_open, left_close, right_open, right_close]``.

The default module keeps the original ``net`` attribute and parameter names so
existing checkpoints load unchanged.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

# RoboTwin 14D ordering: left_arm(0..5), left_grip(6), right_arm(7..12), right_grip(13).
ARM_DIMS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
GRIPPER_DIMS = (6, 13)


def _hidden_layers(
    input_dim: int, hidden_dims: Sequence[int], dropout: float
) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    current = int(input_dim)
    for hidden in hidden_dims:
        layers.extend(
            [
                nn.LayerNorm(current),
                nn.Linear(current, int(hidden)),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            ]
        )
        current = int(hidden)
    return nn.Sequential(*layers), current


class GripperHead(nn.Module):
    """Independent absolute gripper-command head with optional event logits."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dims: Sequence[int] = (512, 512),
        action_chunk_size: int = 32,
        dropout: float = 0.0,
        with_events: bool = False,
    ) -> None:
        super().__init__()
        if not hidden_dims or any(int(dim) <= 0 for dim in hidden_dims):
            raise ValueError("gripper hidden_dims must contain positive integers")
        self.input_dim = int(input_dim)
        self.action_chunk_size = int(action_chunk_size)
        self.with_events = bool(with_events)
        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        trunk, current = _hidden_layers(self.input_dim, self.hidden_dims, dropout)
        self.trunk = nn.Sequential(trunk, nn.LayerNorm(current))
        self.command = nn.Linear(current, self.action_chunk_size * 2)
        self.event = (
            nn.Linear(current, self.action_chunk_size * 4) if self.with_events else None
        )

    def forward(
        self, joint_latent: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        base = self.trunk(joint_latent)
        batch = joint_latent.shape[0]
        command = self.command(base).reshape(batch, self.action_chunk_size, 2)
        events = (
            self.event(base).reshape(batch, self.action_chunk_size, 4)
            if self.event is not None
            else None
        )
        return command, events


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
        representation: str = "absolute",
        arm_zero_init: bool = False,
        split_gripper: bool = False,
        gripper_hidden_dims: Sequence[int] = (512, 512),
        use_event_head: bool = False,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or action_chunk_size <= 0 or action_dim <= 0:
            raise ValueError("input_dim, action_chunk_size and action_dim must be positive")
        if not hidden_dims or any(int(dim) <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if representation not in ("absolute", "relative_arm"):
            raise ValueError(
                f"representation must be 'absolute' or 'relative_arm', got {representation!r}"
            )
        if action_dim != 14:
            raise ValueError("RoboTwin V2.1 action heads require action_dim=14")
        if use_event_head and not split_gripper:
            raise ValueError("use_event_head requires split_gripper=True")
        self.input_dim = int(input_dim)
        self.action_chunk_size = int(action_chunk_size)
        self.action_dim = int(action_dim)
        self.hidden_dims = tuple(int(dim) for dim in hidden_dims)
        self.representation = str(representation)
        self.arm_zero_init = bool(arm_zero_init)
        self.split_gripper = bool(split_gripper)
        self.use_event_head = bool(use_event_head)
        self.net: nn.Sequential | None = None
        self.trunk: nn.Sequential | None = None
        self.arm_output: nn.Linear | None = None
        self.gripper_head: GripperHead | None = None

        if not self.split_gripper:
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
            layers.extend(
                [nn.LayerNorm(current), nn.Linear(current, self.action_chunk_size * self.action_dim)]
            )
            self.net = nn.Sequential(*layers)
            if self.representation == "relative_arm" and self.arm_zero_init:
                self._zero_arm_output_rows()
        else:
            trunk, current = _hidden_layers(self.input_dim, self.hidden_dims, dropout)
            self.trunk = nn.Sequential(trunk, nn.LayerNorm(current))
            self.arm_output = nn.Linear(current, self.action_chunk_size * len(ARM_DIMS))
            if self.representation == "relative_arm" and self.arm_zero_init:
                nn.init.zeros_(self.arm_output.weight)
                nn.init.zeros_(self.arm_output.bias)
            self.gripper_head = GripperHead(
                input_dim=self.input_dim,
                hidden_dims=tuple(int(dim) for dim in gripper_hidden_dims),
                action_chunk_size=self.action_chunk_size,
                dropout=float(dropout),
                with_events=self.use_event_head,
            )

    def _zero_arm_output_rows(self) -> None:
        """Zero the arm rows of the shared output layer (keeps gripper rows)."""
        assert self.net is not None
        final = self.net[-1]
        if not isinstance(final, nn.Linear):
            raise RuntimeError("shared action head does not end with a Linear layer")
        chunk, dim = self.action_chunk_size, self.action_dim
        arm_mask = torch.zeros(chunk, dim, dtype=final.weight.dtype)
        arm_mask[:, list(ARM_DIMS)] = 1.0
        row_mask = arm_mask.reshape(-1, 1)
        with torch.no_grad():
            final.weight.mul_(1.0 - row_mask)
            final.bias.mul_(1.0 - arm_mask.reshape(-1))

    @property
    def output_dim(self) -> int:
        return self.action_chunk_size * self.action_dim

    def _assemble(
        self, arms: torch.Tensor, gripper: torch.Tensor
    ) -> torch.Tensor:
        """Interleave 12 arm dims and 2 gripper dims into the 14D order."""
        return torch.cat(
            [arms[:, :, :6], gripper[:, :, :1], arms[:, :, 6:], gripper[:, :, 1:]], dim=-1
        )

    def forward_parts(
        self,
        joint_latent: torch.Tensor,
        arm_reference_norm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if joint_latent.ndim != 2 or joint_latent.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected joint_latent [B, {self.input_dim}], got {tuple(joint_latent.shape)}"
            )
        batch = joint_latent.shape[0]
        arm_delta: torch.Tensor | None = None
        events: torch.Tensor | None = None
        if not self.split_gripper:
            assert self.net is not None
            raw = self.net(joint_latent).reshape(batch, self.action_chunk_size, self.action_dim)
            if self.representation == "relative_arm":
                if arm_reference_norm is None:
                    raise ValueError(
                        "arm_reference_norm is required for a relative_arm action head"
                    )
                gripper = raw[..., list(GRIPPER_DIMS)]
                arm_delta = raw[..., list(ARM_DIMS)]
                arms = arm_reference_norm.unsqueeze(1) + arm_delta
                action = self._assemble(arms, gripper)
            else:
                action = raw
                gripper = raw[..., list(GRIPPER_DIMS)]
            return {
                "action": action,
                "arm_delta": arm_delta,
                "gripper": gripper,
                "events": None,
            }

        assert self.trunk is not None and self.arm_output is not None and self.gripper_head is not None
        base = self.trunk(joint_latent)
        arms = self.arm_output(base).reshape(batch, self.action_chunk_size, len(ARM_DIMS))
        gripper, events = self.gripper_head(joint_latent)
        if self.representation == "relative_arm":
            if arm_reference_norm is None:
                raise ValueError(
                    "arm_reference_norm is required for a relative_arm action head"
                )
            arm_delta = arms
            arms = arm_reference_norm.unsqueeze(1) + arm_delta
        action = self._assemble(arms, gripper)
        return {
            "action": action,
            "arm_delta": arm_delta,
            "gripper": gripper,
            "events": events,
        }

    def forward(
        self,
        joint_latent: torch.Tensor,
        arm_reference_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_parts(joint_latent, arm_reference_norm=arm_reference_norm)["action"]


__all__ = ["ARM_DIMS", "GRIPPER_DIMS", "BimanualActionHead", "GripperHead"]
