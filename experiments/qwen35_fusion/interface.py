"""Learnable structured-condition interface between Qwen labels and Roll-JEPA."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import torch
from torch import nn

from .schema import (
    DIRECTIONS,
    GRIPPERS,
    MAX_STEPS,
    RELATIONS,
    SKILLS,
    STEP_FIELDS,
    StructuredCondition,
)


def build_object_vocab(conditions: Iterable[StructuredCondition]) -> list[str]:
    """Collect free-form source/target phrases from a label set."""
    phrases: set[str] = set()
    for condition in conditions:
        for step in condition.steps:
            for value in (step.source, step.target):
                if value not in ("none", "<unk>"):
                    phrases.add(value)
    return sorted(phrases)


class StructuredConditionEncoder(nn.Module):
    """Map categorical plan fields plus continuous speed to an embedding.

    The output is deliberately a dense vector in Roll-JEPA's 384-d task-embedding
    space, not a pooled LLM hidden state. It is trained by the fusion scripts.
    """

    encoder_type = "mlp"

    def __init__(
        self,
        embed_dim: int,
        *,
        object_vocab: Iterable[str] = (),
        max_steps: int = MAX_STEPS,
        field_dim: int = 48,
        step_dim: int = 64,
        hidden_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 1 <= max_steps <= MAX_STEPS:
            raise ValueError(f"max_steps must be in [1, {MAX_STEPS}]")
        if min(embed_dim, field_dim, step_dim, hidden_dim) <= 0:
            raise ValueError("embed_dim, field_dim, step_dim and hidden_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.embed_dim = int(embed_dim)
        self.max_steps = int(max_steps)
        self.field_dim = int(field_dim)
        self.step_dim = int(step_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.object_vocab = sorted(
            {" ".join(str(value).strip().lower().replace("_", " ").split())
             for value in object_vocab} - {"", "none", "<unk>"}
        )

        self.vocabs: dict[str, list[str]] = {
            "skill": ["<unk>", *SKILLS],
            "source": ["<unk>", "none", *self.object_vocab],
            "target": ["<unk>", "none", *self.object_vocab],
            "relation": ["<unk>", *RELATIONS],
            "direction": ["<unk>", *DIRECTIONS],
            "gripper": ["<unk>", *GRIPPERS],
        }
        self._vocab_index = {
            field: {value: index for index, value in enumerate(values)}
            for field, values in self.vocabs.items()
        }
        self.field_embeddings = nn.ModuleDict({
            field: nn.Embedding(len(self.vocabs[field]), self.field_dim)
            for field in STEP_FIELDS
        })
        self.speed_projection = nn.Linear(2, self.field_dim)
        step_input_dim = (len(STEP_FIELDS) + 1) * self.field_dim
        self.step_encoder = nn.Sequential(
            nn.LayerNorm(step_input_dim),
            nn.Linear(step_input_dim, self.step_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
        )
        self.position_embeddings = nn.Parameter(torch.empty(self.max_steps, self.step_dim))
        nn.init.trunc_normal_(self.position_embeddings, std=0.02)
        self.output = nn.Sequential(
            nn.LayerNorm(self.max_steps * self.step_dim),
            nn.Linear(self.max_steps * self.step_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.embed_dim),
        )

    @property
    def device(self) -> torch.device:
        return self.position_embeddings.device

    def config_dict(self) -> dict[str, Any]:
        """Everything needed to rebuild the module before loading its state dict."""
        return {
            "encoder_type": self.encoder_type,
            "embed_dim": self.embed_dim,
            "object_vocab": list(self.object_vocab),
            "max_steps": self.max_steps,
            "field_dim": self.field_dim,
            "step_dim": self.step_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
        }

    def vectorize_conditions(
        self, conditions: Sequence[StructuredCondition], device: str | torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        """Convert conditions into padded categorical IDs, speed features and masks."""
        if not conditions:
            raise ValueError("conditions must not be empty")
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        batch = len(conditions)
        field_ids = torch.zeros(
            (batch, self.max_steps, len(STEP_FIELDS)), dtype=torch.long, device=target_device
        )
        speed_features = torch.zeros(
            (batch, self.max_steps, 2), dtype=torch.float32, device=target_device
        )
        step_mask = torch.zeros(
            (batch, self.max_steps), dtype=torch.bool, device=target_device
        )
        for batch_index, condition in enumerate(conditions):
            if not isinstance(condition, StructuredCondition):
                raise TypeError("conditions must contain StructuredCondition instances")
            if len(condition.steps) > self.max_steps:
                raise ValueError(
                    f"Condition has {len(condition.steps)} steps but interface supports "
                    f"{self.max_steps}"
                )
            for step_index, step in enumerate(condition.steps):
                for field_index, field in enumerate(STEP_FIELDS):
                    value = getattr(step, field)
                    field_ids[batch_index, step_index, field_index] = (
                        self._vocab_index[field].get(value, 0)
                    )
                if step.speed is not None:
                    speed_features[batch_index, step_index, 0] = 2.0 * step.speed - 1.0
                    speed_features[batch_index, step_index, 1] = 1.0
                step_mask[batch_index, step_index] = True
        return {
            "field_ids": field_ids,
            "speed_features": speed_features,
            "step_mask": step_mask,
        }

    def forward(
        self,
        field_ids: torch.Tensor,
        speed_features: torch.Tensor,
        step_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode a tensorized batch; returns ``[batch, embed_dim]``."""
        expected = (field_ids.shape[0], self.max_steps, len(STEP_FIELDS))
        if tuple(field_ids.shape) != expected:
            raise ValueError(f"Expected field_ids shape {expected}, got {tuple(field_ids.shape)}")
        if tuple(speed_features.shape) != (field_ids.shape[0], self.max_steps, 2):
            raise ValueError(
                f"Expected speed_features shape {(field_ids.shape[0], self.max_steps, 2)}, "
                f"got {tuple(speed_features.shape)}"
            )
        if tuple(step_mask.shape) != (field_ids.shape[0], self.max_steps):
            raise ValueError(
                f"Expected step_mask shape {(field_ids.shape[0], self.max_steps)}, "
                f"got {tuple(step_mask.shape)}"
            )
        embedded = [
            self.field_embeddings[field](field_ids[..., index])
            for index, field in enumerate(STEP_FIELDS)
        ]
        embedded.append(
            self.speed_projection(speed_features.to(dtype=embedded[0].dtype))
        )
        step_inputs = torch.cat(embedded, dim=-1)
        step_hidden = self.step_encoder(step_inputs)
        step_hidden = step_hidden + self.position_embeddings[: self.max_steps]
        step_hidden = step_hidden * step_mask.unsqueeze(-1).to(dtype=step_hidden.dtype)
        return self.output(step_hidden.flatten(1))

    def forward_conditions(
        self, conditions: Sequence[StructuredCondition], device: str | torch.device | None = None
    ) -> torch.Tensor:
        """Convenience path for inference or distillation."""
        batch = self.vectorize_conditions(conditions, device=device or self.device)
        return self(
            batch["field_ids"].to(self.device),
            batch["speed_features"].to(self.device),
            batch["step_mask"].to(self.device),
        )


class AdditiveConditionEncoder(nn.Module):
    """π1-inspired factorized condition encoder for action-native training.

    Every semantic field (skill, source, target, relation, direction, gripper,
    speed) is projected independently and summed over ordered steps. The
    factorized inductive bias lets action supervision share skill, object and
    relation effects across tasks instead of memorizing a whole-plan table.
    """

    encoder_type = "additive"

    def __init__(
        self,
        embed_dim: int,
        *,
        object_vocab: Iterable[str] = (),
        max_steps: int = MAX_STEPS,
        field_dim: int = 32,
        dropout: float = 0.0,
        field_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 1 <= max_steps <= MAX_STEPS:
            raise ValueError(f"max_steps must be in [1, {MAX_STEPS}]")
        if embed_dim <= 0 or field_dim <= 0:
            raise ValueError("embed_dim and field_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= field_dropout < 1.0:
            raise ValueError("field_dropout must be in [0, 1)")
        self.embed_dim = int(embed_dim)
        self.max_steps = int(max_steps)
        self.field_dim = int(field_dim)
        self.dropout = float(dropout)
        self.field_dropout = float(field_dropout)
        self.object_vocab = sorted(
            {" ".join(str(value).strip().lower().replace("_", " ").split())
             for value in object_vocab} - {"", "none", "<unk>"}
        )
        self.vocabs: dict[str, list[str]] = {
            "skill": ["<unk>", *SKILLS],
            "source": ["<unk>", "none", *self.object_vocab],
            "target": ["<unk>", "none", *self.object_vocab],
            "relation": ["<unk>", *RELATIONS],
            "direction": ["<unk>", *DIRECTIONS],
            "gripper": ["<unk>", *GRIPPERS],
        }
        self._vocab_index = {
            field: {value: index for index, value in enumerate(values)}
            for field, values in self.vocabs.items()
        }
        self.field_embeddings = nn.ModuleDict({
            field: nn.Embedding(len(self.vocabs[field]), self.field_dim)
            for field in STEP_FIELDS
        })
        self.field_projections = nn.ModuleDict({
            field: nn.Linear(self.field_dim, self.embed_dim, bias=False)
            for field in STEP_FIELDS
        })
        self.speed_projection = nn.Linear(2, self.field_dim)
        self.speed_output = nn.Linear(self.field_dim, self.embed_dim, bias=False)
        self.position_embeddings = nn.Parameter(
            torch.empty(self.max_steps, self.embed_dim)
        )
        nn.init.trunc_normal_(self.position_embeddings, std=0.02)
        self.bias = nn.Parameter(torch.zeros(self.embed_dim))
        self.output_norm = nn.LayerNorm(self.embed_dim)
        self.dropout_layer = nn.Dropout(self.dropout)

    @property
    def device(self) -> torch.device:
        return self.bias.device

    def config_dict(self) -> dict[str, Any]:
        return {
            "encoder_type": self.encoder_type,
            "embed_dim": self.embed_dim,
            "object_vocab": list(self.object_vocab),
            "max_steps": self.max_steps,
            "field_dim": self.field_dim,
            "dropout": self.dropout,
            "field_dropout": self.field_dropout,
        }

    def vectorize_conditions(
        self, conditions: Sequence[StructuredCondition], device: str | torch.device | None = None
    ) -> dict[str, torch.Tensor]:
        if not conditions:
            raise ValueError("conditions must not be empty")
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        batch = len(conditions)
        field_ids = torch.zeros(
            (batch, self.max_steps, len(STEP_FIELDS)), dtype=torch.long, device=target_device
        )
        speed_features = torch.zeros(
            (batch, self.max_steps, 2), dtype=torch.float32, device=target_device
        )
        step_mask = torch.zeros(
            (batch, self.max_steps), dtype=torch.bool, device=target_device
        )
        for batch_index, condition in enumerate(conditions):
            if not isinstance(condition, StructuredCondition):
                raise TypeError("conditions must contain StructuredCondition instances")
            if len(condition.steps) > self.max_steps:
                raise ValueError(
                    f"Condition has {len(condition.steps)} steps but interface supports "
                    f"{self.max_steps}"
                )
            for step_index, step in enumerate(condition.steps):
                for field_index, field in enumerate(STEP_FIELDS):
                    value = getattr(step, field)
                    field_ids[batch_index, step_index, field_index] = (
                        self._vocab_index[field].get(value, 0)
                    )
                if step.speed is not None:
                    speed_features[batch_index, step_index, 0] = 2.0 * step.speed - 1.0
                    speed_features[batch_index, step_index, 1] = 1.0
                step_mask[batch_index, step_index] = True
        return {
            "field_ids": field_ids,
            "speed_features": speed_features,
            "step_mask": step_mask,
        }

    def _drop_fields(self, embedded: torch.Tensor) -> torch.Tensor:
        if not self.training or self.field_dropout <= 0.0:
            return embedded
        drop = torch.bernoulli(
            torch.full(
                (embedded.shape[0], embedded.shape[1], 1),
                self.field_dropout,
                dtype=embedded.dtype,
                device=embedded.device,
            )
        )
        return embedded * (1.0 - drop) / (1.0 - self.field_dropout)

    def forward(
        self,
        field_ids: torch.Tensor,
        speed_features: torch.Tensor,
        step_mask: torch.Tensor,
    ) -> torch.Tensor:
        expected = (field_ids.shape[0], self.max_steps, len(STEP_FIELDS))
        if tuple(field_ids.shape) != expected:
            raise ValueError(f"Expected field_ids shape {expected}, got {tuple(field_ids.shape)}")
        if tuple(speed_features.shape) != (field_ids.shape[0], self.max_steps, 2):
            raise ValueError(
                f"Expected speed_features shape {(field_ids.shape[0], self.max_steps, 2)}, "
                f"got {tuple(speed_features.shape)}"
            )
        if tuple(step_mask.shape) != (field_ids.shape[0], self.max_steps):
            raise ValueError(
                f"Expected step_mask shape {(field_ids.shape[0], self.max_steps)}, "
                f"got {tuple(step_mask.shape)}"
            )
        dtype = next(self.parameters()).dtype
        mask = step_mask.unsqueeze(-1).to(dtype=dtype)
        total = torch.zeros(
            (field_ids.shape[0], self.embed_dim), dtype=dtype, device=field_ids.device
        )
        for index, field in enumerate(STEP_FIELDS):
            embedded = self.field_embeddings[field](field_ids[..., index])
            embedded = self._drop_fields(embedded)
            total = total + (
                self.field_projections[field](embedded) * mask
            ).sum(dim=1)
        speed = self.speed_projection(speed_features.to(dtype=dtype))
        total = total + (self.speed_output(speed) * mask).sum(dim=1)
        for step_index in range(self.max_steps):
            total = total + (
                self.position_embeddings[step_index].unsqueeze(0)
                * step_mask[:, step_index:step_index + 1].to(dtype=dtype)
            )
        total = total + self.bias.unsqueeze(0)
        return self.output_norm(self.dropout_layer(total))

    def forward_conditions(
        self, conditions: Sequence[StructuredCondition], device: str | torch.device | None = None
    ) -> torch.Tensor:
        batch = self.vectorize_conditions(conditions, device=device or self.device)
        return self(
            batch["field_ids"].to(self.device),
            batch["speed_features"].to(self.device),
            batch["step_mask"].to(self.device),
        )


_ENCODER_CLASSES: dict[str, type[nn.Module]] = {
    "mlp": StructuredConditionEncoder,
    "additive": AdditiveConditionEncoder,
}


def create_condition_encoder(config: dict[str, Any]) -> nn.Module:
    """Instantiate either interface variant from a saved ``config_dict``."""
    config = dict(config)
    encoder_type = config.pop("encoder_type", "mlp")
    if encoder_type not in _ENCODER_CLASSES:
        raise ValueError(
            f"Unknown encoder_type {encoder_type!r}; choose from {list(_ENCODER_CLASSES)}"
        )
    return _ENCODER_CLASSES[encoder_type](**config)


def expand_object_vocab(
    encoder: nn.Module,
    conditions: Iterable[StructuredCondition],
) -> nn.Module:
    """Return an encoder whose object vocabulary also covers ``conditions``.

    Existing rows are copied by token (not by index), so expanding the sorted
    vocabulary does not change predictions for previously known phrases. New
    source/target rows are initialized from the old ``<unk>`` row and are learned
    during action-supervised fine-tuning. If nothing is missing, the input
    encoder is returned unchanged.
    """
    new_phrases = sorted(set(build_object_vocab(conditions)) - set(encoder.object_vocab))
    if not new_phrases:
        return encoder
    old_device = encoder.device
    old_dtype = next(encoder.parameters()).dtype
    config = encoder.config_dict()
    config["object_vocab"] = [*encoder.object_vocab, *new_phrases]
    expanded = create_condition_encoder(config)
    old_state = encoder.state_dict()
    new_state = expanded.state_dict()
    with torch.no_grad():
        for key, value in old_state.items():
            if key in (
                "field_embeddings.source.weight",
                "field_embeddings.target.weight",
            ):
                continue
            new_state[key].copy_(value)
        for field in ("source", "target"):
            old_vocab = encoder.vocabs[field]
            new_vocab = expanded.vocabs[field]
            old_weight = old_state[f"field_embeddings.{field}.weight"]
            new_weight = new_state[f"field_embeddings.{field}.weight"]
            for new_index, token in enumerate(new_vocab):
                source_index = old_vocab.index(token) if token in old_vocab else 0
                new_weight[new_index].copy_(old_weight[source_index])
    expanded.load_state_dict(new_state)
    return expanded.to(device=old_device, dtype=old_dtype)


__all__ = [
    "AdditiveConditionEncoder",
    "StructuredConditionEncoder",
    "build_object_vocab",
    "create_condition_encoder",
    "expand_object_vocab",
]
