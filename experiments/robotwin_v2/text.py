"""Structured semantic tokens for Roll-JEPA V2.

The task plan is converted into three role phrases for the SigLIP 2 text tower
(source, target, task/goal) plus categorical field IDs.  ``PlanSemanticEncoder``
fuses the contextual phrase embeddings with explicit skill/arm/relation
embeddings and returns three role tokens for the task-guided fusion adapter.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .schema import (
    ARMS,
    DIRECTIONS,
    HAND_ARMS,
    RELATIONS,
    SKILLS,
    Subtask,
    TaskPlan,
)

ROLE_NAMES = ("source", "target", "task")
FIELD_VOCABS: dict[str, tuple[str, ...]] = {
    "skill": SKILLS,
    "arm": ARMS,
    "relation": RELATIONS,
    "direction": DIRECTIONS,
    "from_arm": HAND_ARMS,
    "to_arm": HAND_ARMS,
}
# Fields that enrich the target and task tokens respectively.  Keeping these
# assignments explicit makes the structured conditioning auditable.
TARGET_FIELDS = ("relation", "direction")
TASK_FIELDS = ("skill", "arm", "from_arm", "to_arm")


def build_role_phrases(plan: TaskPlan, step_index: int) -> dict[str, str]:
    """Return role-tagged phrases for the current subtask.

    These are encoded by the SigLIP 2 text tower.  The plan-level goal is kept
    in the task phrase so the token still carries global intent when the
    current subtask changes.
    """
    step = plan.task_at(step_index)
    source = f"source object: {step.source}"
    target_parts = [f"target: {step.target}"]
    if step.relation != "none":
        target_parts.append(f"relation: {step.relation.replace('_', ' ')}")
    if step.direction != "none":
        target_parts.append(f"direction: {step.direction}")
    target = "; ".join(target_parts)
    task_parts = [
        f"skill: {step.skill}",
        f"arm: {step.arm}",
        f"goal: {plan.goal}",
    ]
    if step.skill == "handover":
        task_parts.extend([f"from arm: {step.from_arm}", f"to arm: {step.to_arm}"])
    if step.gripper != "none":
        task_parts.append(f"gripper: {step.gripper}")
    task = "; ".join(task_parts)
    return {"source": source, "target": target, "task": task}


def field_ids_for_step(step: Subtask) -> dict[str, int]:
    """Return categorical indices for the structured field embeddings."""
    return {
        "skill": SKILLS.index(step.skill),
        "arm": ARMS.index(step.arm),
        "relation": RELATIONS.index(step.relation),
        "direction": DIRECTIONS.index(step.direction),
        "from_arm": HAND_ARMS.index(step.from_arm),
        "to_arm": HAND_ARMS.index(step.to_arm),
    }


def plan_step_features(plan: TaskPlan, step_index: int) -> tuple[dict[str, str], dict[str, int]]:
    """Convenience helper returning ``(role_phrases, field_ids)`` for a step."""
    step = plan.task_at(step_index)
    return build_role_phrases(plan, step_index), field_ids_for_step(step)


def tokenize_role_phrases(
    tokenizer,
    phrases: Sequence[Mapping[str, str]],
    *,
    max_length: int = 64,
) -> dict[str, torch.Tensor]:
    """Tokenize a batch of role-phrase mappings with the SigLIP 2 tokenizer.

    Returns ``input_ids`` and ``attention_mask`` shaped ``[B, 3, L]``.
    """
    flat: list[str] = []
    for phrase_map in phrases:
        if set(phrase_map) != set(ROLE_NAMES):
            raise ValueError(f"Expected role phrases {ROLE_NAMES}, got {sorted(phrase_map)}")
        flat.extend(phrase_map[name] for name in ROLE_NAMES)
    encoded = tokenizer(
        flat,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        return_attention_mask=True,
    )
    batch = len(phrases)
    input_ids = encoded["input_ids"].reshape(batch, len(ROLE_NAMES), -1)
    attention_mask = encoded["attention_mask"].reshape(batch, len(ROLE_NAMES), -1)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def collate_field_ids(
    fields: Sequence[Mapping[str, int]],
    *,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Stack per-step field IDs into tensors keyed by field name."""
    if not fields:
        raise ValueError("fields must not be empty")
    output = {}
    for name in FIELD_VOCABS:
        values = [int(item[name]) for item in fields]
        output[name] = torch.tensor(values, dtype=torch.long, device=device)
    return output


class PlanSemanticEncoder(nn.Module):
    """Fuse SigLIP phrase embeddings with structured task fields.

    ``phrase_embeddings`` is ``[B, 3, text_dim]`` in role order
    ``(source, target, task)``.  Relation/direction embeddings enrich the target
    token; skill/arm/handover embeddings enrich the task token.  The source
    token only receives the projected source phrase plus its role embedding.
    """

    def __init__(
        self,
        text_dim: int = 768,
        model_dim: int = 384,
        *,
        dropout: float = 0.0,
        field_vocabs: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        super().__init__()
        if text_dim <= 0 or model_dim <= 0:
            raise ValueError("text_dim and model_dim must be positive")
        self.text_dim = int(text_dim)
        self.model_dim = int(model_dim)
        vocabs = field_vocabs or FIELD_VOCABS
        self.field_vocabs = {name: tuple(values) for name, values in vocabs.items()}
        missing = set(FIELD_VOCABS) - set(self.field_vocabs)
        if missing:
            raise ValueError(f"field_vocabs is missing fields: {sorted(missing)}")
        self.text_projection = nn.Linear(self.text_dim, self.model_dim)
        self.role_embedding = nn.Embedding(len(ROLE_NAMES), self.model_dim)
        self.field_embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(len(self.field_vocabs[name]), self.model_dim)
                for name in FIELD_VOCABS
            }
        )
        self.dropout = nn.Dropout(float(dropout))
        self.out_norm = nn.LayerNorm(self.model_dim)

    def forward(
        self,
        phrase_embeddings: torch.Tensor,
        field_ids: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if phrase_embeddings.ndim != 3 or phrase_embeddings.shape[1] != len(ROLE_NAMES):
            raise ValueError(
                f"Expected phrase_embeddings [B, {len(ROLE_NAMES)}, text_dim], got "
                f"{tuple(phrase_embeddings.shape)}"
            )
        if phrase_embeddings.shape[-1] != self.text_dim:
            raise ValueError(
                f"Expected text_dim={self.text_dim}, got {phrase_embeddings.shape[-1]}"
            )
        batch = phrase_embeddings.shape[0]
        device = phrase_embeddings.device
        tokens = self.text_projection(phrase_embeddings)
        role_ids = torch.arange(len(ROLE_NAMES), device=device)
        tokens = tokens + self.role_embedding(role_ids).unsqueeze(0)
        if field_ids is not None:
            for name, embedding in self.field_embeddings.items():
                ids = field_ids.get(name)
                if ids is None:
                    continue
                if ids.shape != (batch,):
                    raise ValueError(
                        f"field_ids[{name!r}] must have shape ({batch},), got {tuple(ids.shape)}"
                    )
                vector = embedding(ids.to(device)).unsqueeze(1)  # [B, 1, D]
                if name in TARGET_FIELDS:
                    tokens = torch.cat(
                        [tokens[:, :1], tokens[:, 1:2] + vector, tokens[:, 2:]], dim=1
                    )
                elif name in TASK_FIELDS:
                    tokens = torch.cat(
                        [tokens[:, :2], tokens[:, 2:] + vector], dim=1
                    )
        return self.out_norm(self.dropout(tokens))


__all__ = [
    "FIELD_VOCABS",
    "PlanSemanticEncoder",
    "ROLE_NAMES",
    "TARGET_FIELDS",
    "TASK_FIELDS",
    "build_role_phrases",
    "collate_field_ids",
    "field_ids_for_step",
    "plan_step_features",
    "tokenize_role_phrases",
]
