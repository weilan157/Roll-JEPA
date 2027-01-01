"""Task-guided visual fusion adapter for Roll-JEPA V2.

The adapter turns SigLIP 2 patch tokens plus three role tokens (source, target,
task) into four 384-d features: source, target, scene and task.  The scene path
is intentionally **not** conditioned on the current subtask, so the JEPA latent
does not mistake a language/phase change for a physical state change.
"""

from __future__ import annotations

from typing import Mapping

import torch
from torch import nn

from .text import ROLE_NAMES


def _padding_mask(valid_mask: torch.Tensor | None) -> torch.Tensor | None:
    if valid_mask is None:
        return None
    if valid_mask.ndim != 2:
        raise ValueError(f"visual_mask must be [B, N], got {tuple(valid_mask.shape)}")
    mask = valid_mask.bool()
    if not bool(mask.any(dim=1).all()):
        raise ValueError("Every sample must have at least one valid visual token")
    return ~mask


class _CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_padding_mask: torch.Tensor | None,
        *,
        need_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        normalized_q = self.norm_q(query)
        normalized_kv = self.norm_kv(key_value)
        output, weights = self.attn(
            normalized_q,
            normalized_kv,
            normalized_kv,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        return query + self.dropout(output), weights


class _FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class _SceneBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.cross = _CrossAttention(dim, num_heads, dropout)
        self.ffn = _FeedForward(dim, ffn_dim, dropout)

    def forward(
        self,
        query: torch.Tensor,
        visual: torch.Tensor,
        visual_padding_mask: torch.Tensor | None,
        *,
        need_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        query, weights = self.cross(
            query, visual, visual_padding_mask, need_weights=need_weights
        )
        return self.ffn(query), weights


class _RoleBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.cross = _CrossAttention(dim, num_heads, dropout)
        self.norm_self = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.ffn = _FeedForward(dim, ffn_dim, dropout)

    def forward(
        self,
        roles: torch.Tensor,
        scene_token: torch.Tensor,
        visual: torch.Tensor,
        visual_padding_mask: torch.Tensor | None,
        *,
        need_weights: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        keys_values = torch.cat([scene_token, visual], dim=1)
        if visual_padding_mask is None:
            kv_mask = None
        else:
            batch = visual.shape[0]
            kv_mask = torch.cat(
                [
                    torch.zeros(batch, 1, dtype=torch.bool, device=visual.device),
                    visual_padding_mask,
                ],
                dim=1,
            )
        roles, weights = self.cross(roles, keys_values, kv_mask, need_weights=need_weights)
        normalized = self.norm_self(roles)
        self_out, _ = self.self_attn(
            normalized, normalized, normalized, need_weights=False
        )
        roles = roles + self.dropout(self_out)
        return self.ffn(roles), weights


class TaskGuidedFusionAdapter(nn.Module):
    """Fuse SigLIP visual tokens with structured semantic role tokens.

    The scene token is produced by a learnable query attending only to visual
    patches.  The three semantic role tokens then attend to the scene token and
    visual patches, exchange information via self-attention, and are refined by
    an FFN.  ``tokens`` returns ``[source, target, scene, task]``, matching the
    action-head input order.
    """

    def __init__(
        self,
        *,
        vision_dim: int = 768,
        model_dim: int = 384,
        num_heads: int = 8,
        num_layers: int = 2,
        num_scene_layers: int = 2,
        ffn_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if model_dim <= 0 or vision_dim <= 0 or num_heads <= 0 or num_layers <= 0:
            raise ValueError("dims, heads and layer counts must be positive")
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if num_scene_layers <= 0:
            raise ValueError("num_scene_layers must be positive")
        self.vision_dim = int(vision_dim)
        self.model_dim = int(model_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.num_scene_layers = int(num_scene_layers)
        self.ffn_dim = int(ffn_dim or model_dim * 4)
        self.role_names = ROLE_NAMES
        self.vision_projection = nn.Linear(self.vision_dim, self.model_dim)
        self.vision_norm = nn.LayerNorm(self.model_dim)
        self.scene_query = nn.Parameter(torch.randn(1, 1, self.model_dim) * 0.02)
        self.scene_layers = nn.ModuleList(
            [
                _SceneBlock(self.model_dim, self.num_heads, self.ffn_dim, float(dropout))
                for _ in range(self.num_scene_layers)
            ]
        )
        self.scene_final_norm = nn.LayerNorm(self.model_dim)
        self.role_layers = nn.ModuleList(
            [
                _RoleBlock(self.model_dim, self.num_heads, self.ffn_dim, float(dropout))
                for _ in range(self.num_layers)
            ]
        )
        self.role_final_norm = nn.LayerNorm(self.model_dim)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        semantic_tokens: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
        *,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        if visual_tokens.ndim != 3:
            raise ValueError(f"visual_tokens must be [B, N, D], got {tuple(visual_tokens.shape)}")
        if visual_tokens.shape[-1] != self.vision_dim:
            raise ValueError(
                f"Expected vision_dim={self.vision_dim}, got {visual_tokens.shape[-1]}"
            )
        if semantic_tokens.ndim != 3 or semantic_tokens.shape[1] != len(ROLE_NAMES):
            raise ValueError(
                f"semantic_tokens must be [B, {len(ROLE_NAMES)}, model_dim], got "
                f"{tuple(semantic_tokens.shape)}"
            )
        if semantic_tokens.shape[-1] != self.model_dim:
            raise ValueError(
                f"Expected model_dim={self.model_dim}, got {semantic_tokens.shape[-1]}"
            )
        batch = visual_tokens.shape[0]
        if semantic_tokens.shape[0] != batch:
            raise ValueError("visual_tokens and semantic_tokens batch sizes differ")
        visual = self.vision_norm(self.vision_projection(visual_tokens))
        visual_padding_mask = _padding_mask(visual_mask)
        scene_query = self.scene_query.expand(batch, -1, -1)
        scene_attention = None
        for layer in self.scene_layers:
            scene_query, scene_attention = layer(
                scene_query,
                visual,
                visual_padding_mask,
                need_weights=return_attention,
            )
        scene = self.scene_final_norm(scene_query[:, 0])  # [B, D]
        roles = semantic_tokens
        role_attention = None
        for layer in self.role_layers:
            roles, role_attention = layer(
                roles,
                scene.unsqueeze(1),
                visual,
                visual_padding_mask,
                need_weights=return_attention,
            )
        roles = self.role_final_norm(roles)
        source = roles[:, 0]
        target = roles[:, 1]
        task = roles[:, 2]
        tokens = torch.stack([source, target, scene, task], dim=1)
        return {
            "scene": scene,
            "source": source,
            "target": target,
            "task": task,
            "tokens": tokens,
            "scene_attention": scene_attention,
            "role_attention": role_attention,
        }

    def component_parameters(self) -> Mapping[str, int]:
        return {
            "fusion": int(sum(p.numel() for p in self.parameters())),
        }


__all__ = ["TaskGuidedFusionAdapter"]
