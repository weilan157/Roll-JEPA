"""Source-trained residual adapter for D2/D3 oracle geometry diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

ORACLE_GEOMETRY_FORMAT = "roll_jepa_oracle_geometry"
ORACLE_GEOMETRY_VERSION = 1


class GeometryResidualAdapter(nn.Module):
    """Small residual head over frozen base actions and oracle geometry.

    The final projection is zero-initialized, so at initialization the policy
    is exactly the frozen base policy.  The adapter is trained only on source
    tasks; at blind evaluation it receives simulator ground-truth geometry.
    """

    def __init__(
        self,
        *,
        geometry_dim: int = 14,
        task_embedding_dim: int = 384,
        action_dim: int = 112,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(geometry_dim, action_dim, hidden_dim) <= 0 or task_embedding_dim < 0:
            raise ValueError(
                "geometry/action/hidden dimensions must be positive; "
                "task_embedding_dim may be 0 to disable task conditioning"
            )
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.geometry_dim = int(geometry_dim)
        self.task_embedding_dim = int(task_embedding_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        input_dim = self.geometry_dim + self.task_embedding_dim + self.action_dim
        self.input_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fc3 = nn.Linear(self.hidden_dim, self.action_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout)
        self.gate = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def config_dict(self) -> dict[str, Any]:
        return {
            "geometry_dim": self.geometry_dim,
            "task_embedding_dim": self.task_embedding_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
        }

    def forward(
        self,
        geometry: torch.Tensor,
        task_embedding: torch.Tensor,
        base_action: torch.Tensor,
    ) -> torch.Tensor:
        geometry = geometry.reshape(geometry.shape[0], -1)
        base_action = base_action.reshape(base_action.shape[0], -1)
        if geometry.shape[1] != self.geometry_dim:
            raise ValueError(
                f"Expected geometry_dim={self.geometry_dim}, got {geometry.shape[1]}"
            )
        if base_action.shape[1] != self.action_dim:
            raise ValueError(
                f"Expected action_dim={self.action_dim}, got {base_action.shape[1]}"
            )
        if self.task_embedding_dim > 0:
            task_embedding = task_embedding.reshape(task_embedding.shape[0], -1)
            if task_embedding.shape[1] != self.task_embedding_dim:
                raise ValueError(
                    f"Expected task_embedding_dim={self.task_embedding_dim}, "
                    f"got {task_embedding.shape[1]}"
                )
            x = torch.cat([geometry, task_embedding, base_action], dim=-1)
        else:
            x = torch.cat([geometry, base_action], dim=-1)
        h = self.drop(self.act(self.fc1(self.input_norm(x))))
        h = self.drop(self.act(self.fc2(h)))
        return self.gate * self.fc3(h)


def save_geometry_adapter(
    path: str | Path,
    adapter: GeometryResidualAdapter,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": ORACLE_GEOMETRY_FORMAT,
            "version": ORACLE_GEOMETRY_VERSION,
            "config": adapter.config_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
            "metadata": dict(metadata or {}),
        },
        destination,
    )
    return destination


def load_geometry_adapter(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[GeometryResidualAdapter, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != ORACLE_GEOMETRY_FORMAT:
        raise ValueError("Not a Roll-JEPA oracle geometry checkpoint")
    if payload.get("version") != ORACLE_GEOMETRY_VERSION:
        raise ValueError(f"Unsupported geometry version: {payload.get('version')}")
    adapter = GeometryResidualAdapter(**dict(payload["config"]))
    adapter.load_state_dict(payload["state_dict"], strict=True)
    adapter.to(device=device, dtype=torch.float32).eval()
    return adapter, dict(payload.get("metadata") or {})


__all__ = [
    "GeometryResidualAdapter",
    "ORACLE_GEOMETRY_FORMAT",
    "ORACLE_GEOMETRY_VERSION",
    "load_geometry_adapter",
    "save_geometry_adapter",
]
