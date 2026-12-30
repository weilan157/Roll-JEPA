"""Roll-JEPA fast policy driven by structured conditions instead of task IDs."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from .interface import StructuredConditionEncoder
from .schema import StructuredCondition


class QwenFusionPolicy(nn.Module):
    """Frozen-compatible wrapper around ``CNNBPTTPolicy``.

    The base policy is unchanged for task-ID inference. Here the condition
    encoder produces vectors in the same 384-d task-embedding space; the base
    ``task_projection`` and action head consume them through the new
    ``task_embedding`` override.
    """

    def __init__(self, base_model: nn.Module, condition_encoder: StructuredConditionEncoder):
        super().__init__()
        if condition_encoder.embed_dim != base_model.embed_dim:
            raise ValueError(
                f"Condition encoder outputs {condition_encoder.embed_dim}-d vectors but "
                f"Roll-JEPA expects {base_model.embed_dim}-d task embeddings"
            )
        self.base_model = base_model
        self.condition_encoder = condition_encoder

    @property
    def embed_dim(self) -> int:
        return self.base_model.embed_dim

    @property
    def device(self) -> torch.device:
        return self.condition_encoder.device

    def encode_conditions(
        self, conditions: Sequence[StructuredCondition],
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        return self.condition_encoder.forward_conditions(
            conditions, device=device or self.device
        )

    def predict_action(
        self, pixel_values: torch.Tensor, state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
    ) -> torch.Tensor:
        """Return normalized action chunks ``[batch, chunk, action_dim]``."""
        features = self.base_model.encode(pixel_values)
        task_embedding = self.condition_encoder.forward_conditions(
            conditions, device=features.device
        )
        return self.base_model.predict_action(
            features, state, task_embedding=task_embedding
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
        action_sequence: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Forward compatible with the base policy's prediction dictionary.

        ``task_ids`` is accepted only for API parity; the wrapper always uses
        the structured conditions and passes ``task_embedding`` to the base.
        """
        del task_ids
        features = self.base_model.encode(pixel_values)
        task_embedding = self.condition_encoder.forward_conditions(
            conditions, device=features.device
        )
        return self.base_model.predict(
            features,
            state,
            action_sequence=action_sequence,
            task_embedding=task_embedding,
        )

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.base_model.denormalize_action(action)


__all__ = ["QwenFusionPolicy"]
