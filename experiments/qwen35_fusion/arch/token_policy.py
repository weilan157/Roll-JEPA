"""Token-level cross-attention conditioning for the Roll-JEPA fusion policy.

This module implements P0-A/P0-B from ``ARCHITECTURE_REVIEW.md``:

* :class:`ConditionTokenTable` turns structured conditions into Qwen-subword
  token sequences. Phrases that were not present while ``token_assets.pt`` was
  built fall back to a per-word lookup and finally to the Qwen ``<unk>`` rows.
* :class:`TokenCrossAttentionConditioner` embeds those tokens together with
  field-type and step embeddings, projects the frozen Qwen rows into the
  policy space, and lets a small set of learnable queries attend jointly over
  the visual adapter tokens and the semantic tokens.
* :class:`TCAPolicy` wires the conditioner into an unmodified Roll-JEPA
  :class:`models.policy.CNNBPTTPolicy`; the pooled output replaces the task-ID
  embedding.
* :func:`save_tca_checkpoint` / :func:`load_tca_checkpoint` make such a policy
  self-contained (base weights, conditioner weights and tokenizer metadata).

No Qwen model is needed at runtime: ``token_assets.pt`` only stores the input
embedding rows required by the known labels.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from torch import nn

from models.policy import create_jepa_model

from ..schema import MAX_STEPS, STEP_FIELDS, StructuredCondition
from .build_token_assets import FIELD_TYPES

PROJECT_ROOT = Path(__file__).resolve().parents[3]

TCA_CHECKPOINT_FORMAT = "roll_jepa_tca"
TCA_CHECKPOINT_VERSION = 1

DEFAULT_FIELD_TYPES: dict[str, int] = dict(FIELD_TYPES)
DEFAULT_MAX_LEN = 64


# ---------------------------------------------------------------------------
# Small normalization helpers shared by the table, conditioner and checkpoints.
# ---------------------------------------------------------------------------


def _normalize_text(value: Any) -> str:
    """Canonical field text used by ``build_token_assets.field_entries``."""
    return str(value).replace("_", " ").strip().lower()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    try:
        converted = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from error
    if converted != value or converted <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return converted


def _resolve_field_types(field_types: Mapping[str, int] | None) -> dict[str, int]:
    resolved = dict(DEFAULT_FIELD_TYPES)
    if field_types is None:
        return resolved
    if not isinstance(field_types, Mapping):
        raise TypeError("field_types must be a mapping from field name to integer id")
    for field, value in field_types.items():
        if isinstance(value, bool):
            raise ValueError(f"field_types[{field!r}] must be a non-negative integer")
        try:
            type_id = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"field_types[{field!r}] must be a non-negative integer, got {value!r}"
            ) from error
        if type_id < 0:
            raise ValueError(
                f"field_types[{field!r}] must be a non-negative integer, got {value!r}"
            )
        resolved[str(field)] = type_id
    return resolved


def _normalize_indices(
    values: Any, vocab_size: int, *, name: str
) -> list[int]:
    if isinstance(values, int) and not isinstance(values, bool):
        values = [values]
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional list of token indices")
        raw_values = values.tolist()
    elif isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of token indices")
    else:
        raw_values = list(values)
    if not raw_values:
        raise ValueError(f"{name} must contain at least one token index")
    indices: list[int] = []
    for value in raw_values:
        if isinstance(value, bool):
            raise ValueError(f"{name} contains a boolean instead of a token index")
        try:
            index = int(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} contains a non-integer token index {value!r}"
            ) from error
        if not 0 <= index < vocab_size:
            raise ValueError(
                f"{name} index {index} is outside the embedding range [0, {vocab_size})"
            )
        indices.append(index)
    return indices


def _normalize_text_to_indices(
    text_to_indices: Mapping[str, Sequence[int]], vocab_size: int
) -> dict[str, list[int]]:
    if not isinstance(text_to_indices, Mapping):
        raise TypeError("text_to_indices must be a mapping from text to token indices")
    mapping: dict[str, list[int]] = {}
    for text, indices in text_to_indices.items():
        if isinstance(indices, (int,)) and not isinstance(indices, bool):
            indices = [indices]
        key = _normalize_text(text)
        if not key:
            raise ValueError("text_to_indices keys must be non-empty strings")
        mapping[key] = _normalize_indices(
            indices, vocab_size, name=f"text_to_indices[{text!r}]"
        )
    return mapping


def _coerce_conditions(conditions: Any) -> list[Any]:
    """Accept a single condition or any sequence of conditions."""
    if isinstance(conditions, Mapping) or hasattr(conditions, "steps"):
        return [conditions]
    if isinstance(conditions, (str, bytes)):
        raise TypeError(
            "conditions must be a StructuredCondition or a sequence of them"
        )
    try:
        return list(conditions)
    except TypeError as error:
        raise TypeError(
            "conditions must be a StructuredCondition or a sequence of them"
        ) from error


def _condition_steps(condition: Any) -> list[Any]:
    if isinstance(condition, Mapping):
        steps = condition.get("steps")
    else:
        steps = getattr(condition, "steps", None)
    if steps is None:
        raise TypeError(
            "Each condition must expose a 'steps' attribute or a 'steps' key"
        )
    return list(steps)


def _step_field(step: Any, field: str) -> Any:
    default = "unknown" if field == "skill" else "none"
    if isinstance(step, Mapping):
        return step.get(field, default)
    return getattr(step, field, default)


def _field_entries_for_steps(steps: Sequence[Any]) -> list[tuple[str, int, str]]:
    """Canonical ``(field, step, text)`` entries for a list of steps.

    Mirrors ``build_token_assets.field_entries``: per step emit skill, source,
    target, relation, direction, gripper; skip absent non-skill fields; skip
    speeds; normalize ``_`` to spaces and lowercase.
    """
    entries: list[tuple[str, int, str]] = []
    for step_index, step in enumerate(steps):
        for field in STEP_FIELDS:
            value = _step_field(step, field)
            if field != "skill" and value in (None, "none", ""):
                continue
            text = _normalize_text(value)
            if text:
                entries.append((field, step_index, text))
    return entries


def _condition_field_entries(condition: Any) -> list[tuple[str, int, str]]:
    return _field_entries_for_steps(_condition_steps(condition))


def _cpu_state_dict(module: nn.Module) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for key, value in module.state_dict().items():
        state[key] = value.detach().to("cpu") if torch.is_tensor(value) else value
    return state


# ---------------------------------------------------------------------------
# P0-A: token table
# ---------------------------------------------------------------------------


class ConditionTokenTable(nn.Module):
    """Map structured conditions to Qwen-subword token sequences.

    The Qwen embedding rows are kept as a frozen float32 buffer. Runtime text
    that is not an exact ``text_to_indices`` key is split on whitespace and each
    word is looked up individually; unknown words expand to ``unk_indices``.
    """

    def __init__(
        self,
        embedding: torch.Tensor,
        text_to_indices: Mapping[str, Sequence[int]],
        unk_indices: Sequence[int],
        field_types: Mapping[str, int] | None = None,
        max_steps: int = MAX_STEPS,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> None:
        super().__init__()
        tensor = torch.as_tensor(embedding)
        if tensor.ndim != 2:
            raise ValueError(
                f"embedding must have shape [vocab, qwen_dim], got {tuple(tensor.shape)}"
            )
        if tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
            raise ValueError(f"embedding must be non-empty, got {tuple(tensor.shape)}")
        tensor = tensor.detach().to(dtype=torch.float32).clone().requires_grad_(False)
        self.register_buffer("embedding", tensor)
        self.vocab_size = int(tensor.shape[0])
        self.qwen_dim = int(tensor.shape[1])
        self.text_to_indices = _normalize_text_to_indices(text_to_indices, self.vocab_size)
        self.unk_indices = _normalize_indices(
            unk_indices, self.vocab_size, name="unk_indices"
        )
        self.field_types = _resolve_field_types(field_types)
        self.max_steps = _positive_int(max_steps, "max_steps")
        self.max_len = _positive_int(max_len, "max_len")
        self.source: str | None = None

    @property
    def num_field_types(self) -> int:
        return max(self.field_types.values()) + 1

    @property
    def device(self) -> torch.device:
        return self.embedding.device

    def extra_repr(self) -> str:
        return (
            f"vocab_size={self.vocab_size}, qwen_dim={self.qwen_dim}, "
            f"max_steps={self.max_steps}, max_len={self.max_len}"
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        max_len: int | None = None,
        max_steps: int | None = None,
    ) -> "ConditionTokenTable":
        """Load ``token_assets.pt`` and build a token table.

        ``max_len`` defaults to the maximum sequence length recorded in the
        assets file (or 64 if absent); it can be overridden explicitly. The
        real asset file has ``max_len=26``.
        """
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Token assets at {path} must be a mapping")
        missing = [
            key for key in ("embedding", "text_to_indices", "unk_indices")
            if key not in payload
        ]
        if missing:
            raise ValueError(f"Token assets at {path} are missing keys: {missing}")
        if max_len is None:
            saved_max_len = payload.get("max_len") or DEFAULT_MAX_LEN
            table_max_len = _positive_int(saved_max_len, "max_len")
        else:
            table_max_len = _positive_int(max_len, "max_len")
        table = cls(
            embedding=payload["embedding"],
            text_to_indices=payload["text_to_indices"],
            unk_indices=payload["unk_indices"],
            field_types=payload.get("field_types"),
            max_steps=MAX_STEPS if max_steps is None else max_steps,
            max_len=table_max_len,
        )
        if payload.get("source") is not None:
            table.source = str(payload["source"])
        return table

    def indices_for_text(self, text: Any) -> list[int]:
        """Return token indices for one field text, using per-word fallback."""
        normalized = _normalize_text(text)
        if not normalized:
            return []
        known = self.text_to_indices.get(normalized)
        if known:
            return list(known)
        indices: list[int] = []
        for word in normalized.split():
            word_indices = self.text_to_indices.get(word)
            if word_indices:
                indices.extend(word_indices)
            else:
                indices.extend(self.unk_indices)
        return indices

    def vectorize(
        self,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
        device: str | torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tensorize one or more conditions.

        Returns ``token_ids``, ``token_types`` and ``token_steps`` (all long
        ``[B, max_len]``) plus a boolean ``token_mask``. Sequences are padded
        to ``max_len``; all-empty conditions fall back to the unknown token
        rows tagged as the skill type at step 0.
        """
        rows = _coerce_conditions(conditions)
        batch = len(rows)
        max_len = self.max_len
        # Use a valid vocabulary index for padded token ids so indexing the
        # embedding table can never fail even if a caller ignores token_mask.
        token_ids = torch.full(
            (batch, max_len), self.unk_indices[0], dtype=torch.long
        )
        token_types = torch.zeros((batch, max_len), dtype=torch.long)
        token_steps = torch.zeros((batch, max_len), dtype=torch.long)
        token_mask = torch.zeros((batch, max_len), dtype=torch.bool)
        skill_type = int(self.field_types["skill"])

        for row_index, condition in enumerate(rows):
            steps = _condition_steps(condition)
            if len(steps) > self.max_steps:
                raise ValueError(
                    f"Condition has {len(steps)} steps but token table supports "
                    f"at most {self.max_steps}"
                )
            ids: list[int] = []
            types: list[int] = []
            step_indices: list[int] = []
            for field, step_index, text in _field_entries_for_steps(steps):
                indices = self.indices_for_text(text)
                if not indices:
                    continue
                type_id = int(self.field_types[field])
                ids.extend(indices)
                types.extend([type_id] * len(indices))
                step_indices.extend([step_index] * len(indices))
            if not ids:
                ids = list(self.unk_indices)
                types = [skill_type] * len(ids)
                step_indices = [0] * len(ids)
            take = min(len(ids), max_len)
            if take:
                token_ids[row_index, :take] = torch.tensor(
                    ids[:take], dtype=torch.long
                )
                token_types[row_index, :take] = torch.tensor(
                    types[:take], dtype=torch.long
                )
                token_steps[row_index, :take] = torch.tensor(
                    step_indices[:take], dtype=torch.long
                )
                token_mask[row_index, :take] = True

        target_device = torch.device(device) if device is not None else None
        if target_device is not None:
            token_ids = token_ids.to(target_device)
            token_types = token_types.to(target_device)
            token_steps = token_steps.to(target_device)
            token_mask = token_mask.to(target_device)
        return {
            "token_ids": token_ids,
            "token_types": token_types,
            "token_steps": token_steps,
            "token_mask": token_mask,
        }

    def vectorize_conditions(
        self,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
        device: str | torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Alias for :meth:`vectorize` matching the existing fusion encoders."""
        return self.vectorize(conditions, device=device)


# ---------------------------------------------------------------------------
# P0-B: token-level cross-attention conditioner
# ---------------------------------------------------------------------------


class TokenCrossAttentionConditioner(nn.Module):
    """Cross-attend learnable queries over visual and semantic tokens.

    Memory is ``[visual_tokens; semantic_tokens]`` where the semantic tokens
    are frozen Qwen rows projected to ``embed_dim`` and augmented with learned
    field-type and step embeddings. Padded semantic positions are excluded both
    from the memory keys (``memory_key_padding_mask``) and from the encoded
    semantic tensor, so changing padded token contents cannot change the output.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        vocab_size: int | None = None,
        qwen_dim: int | None = None,
        text_to_indices: Mapping[str, Sequence[int]] | None = None,
        unk_indices: Sequence[int] | None = None,
        field_types: Mapping[str, int] | None = None,
        max_steps: int = MAX_STEPS,
        num_queries: int = 4,
        num_heads: int = 8,
        depth: int = 2,
        dropout: float = 0.1,
        visual_token_dim: int = 384,
        embedding: torch.Tensor | None = None,
        max_len: int = DEFAULT_MAX_LEN,
    ) -> None:
        super().__init__()
        if text_to_indices is None:
            raise TypeError("text_to_indices is required")
        if unk_indices is None:
            raise TypeError("unk_indices is required")
        embed_dim = _positive_int(embed_dim, "embed_dim")
        num_queries = _positive_int(num_queries, "num_queries")
        num_heads = _positive_int(num_heads, "num_heads")
        depth = _positive_int(depth, "depth")
        max_steps = _positive_int(max_steps, "max_steps")
        max_len = _positive_int(max_len, "max_len")
        visual_token_dim = _positive_int(visual_token_dim, "visual_token_dim")
        if embed_dim % num_heads:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        dropout = float(dropout)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}")

        if embedding is None:
            if vocab_size is None or qwen_dim is None:
                raise TypeError(
                    "vocab_size and qwen_dim are required when embedding is omitted"
                )
            vocab_size = _positive_int(vocab_size, "vocab_size")
            qwen_dim = _positive_int(qwen_dim, "qwen_dim")
            token_embedding = torch.zeros(
                (vocab_size, qwen_dim), dtype=torch.float32
            )
        else:
            token_embedding = torch.as_tensor(embedding)
            if token_embedding.ndim != 2:
                raise ValueError(
                    "embedding must have shape [vocab_size, qwen_dim], got "
                    f"{tuple(token_embedding.shape)}"
                )
            if vocab_size is None:
                vocab_size = int(token_embedding.shape[0])
            if qwen_dim is None:
                qwen_dim = int(token_embedding.shape[1])
            vocab_size = _positive_int(vocab_size, "vocab_size")
            qwen_dim = _positive_int(qwen_dim, "qwen_dim")
            if tuple(token_embedding.shape) != (vocab_size, qwen_dim):
                raise ValueError(
                    f"embedding shape {tuple(token_embedding.shape)} does not match "
                    f"(vocab_size={vocab_size}, qwen_dim={qwen_dim})"
                )
            token_embedding = (
                token_embedding.detach()
                .to(dtype=torch.float32)
                .clone()
                .requires_grad_(False)
            )

        resolved_field_types = _resolve_field_types(field_types)
        num_field_types = max(resolved_field_types.values()) + 1
        resolved_text_to_indices = _normalize_text_to_indices(
            text_to_indices, vocab_size
        )
        resolved_unk_indices = _normalize_indices(
            unk_indices, vocab_size, name="unk_indices"
        )

        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.qwen_dim = qwen_dim
        self.max_steps = max_steps
        self.max_len = max_len
        self.num_queries = num_queries
        self.num_heads = num_heads
        self.depth = depth
        self.dropout = dropout
        self.visual_token_dim = visual_token_dim
        self.field_types = resolved_field_types
        self.num_field_types = num_field_types
        self.text_to_indices = resolved_text_to_indices
        self.unk_indices = resolved_unk_indices

        # The frozen Qwen rows live in the state dict so checkpoints are
        # self-contained and no Qwen model/tokenizer is needed at load time.
        self.register_buffer("token_embedding", token_embedding)

        self.token_type_embedding = nn.Embedding(num_field_types, embed_dim)
        self.step_embedding = nn.Embedding(max_steps, embed_dim)
        nn.init.normal_(self.token_type_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.step_embedding.weight, mean=0.0, std=0.02)

        self.qwen_norm = nn.LayerNorm(qwen_dim)
        self.qwen_proj = nn.Linear(qwen_dim, embed_dim)

        self.queries = nn.Parameter(torch.empty(1, num_queries, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)

        if visual_token_dim != embed_dim:
            self.visual_norm: nn.Module | None = nn.LayerNorm(visual_token_dim)
            self.visual_proj: nn.Module | None = nn.Linear(
                visual_token_dim, embed_dim
            )
        else:
            self.visual_norm = None
            self.visual_proj = None

        self.layers = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d_model=embed_dim,
                    nhead=num_heads,
                    dim_feedforward=4 * embed_dim,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(embed_dim)
        self.output_proj = nn.Linear(embed_dim, embed_dim)

    @property
    def device(self) -> torch.device:
        return self.token_embedding.device

    def config_dict(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this module.

        The tensor ``embedding`` is deliberately excluded; it is stored in the
        state dict as the ``token_embedding`` buffer and must be loaded from
        there. ``max_len`` is included so a rebuilt ``ConditionTokenTable`` can
        use exactly the same truncation length.
        """
        return {
            "embed_dim": int(self.embed_dim),
            "vocab_size": int(self.vocab_size),
            "qwen_dim": int(self.qwen_dim),
            "text_to_indices": {
                key: list(value) for key, value in self.text_to_indices.items()
            },
            "unk_indices": list(self.unk_indices),
            "field_types": dict(self.field_types),
            "max_steps": int(self.max_steps),
            "num_queries": int(self.num_queries),
            "num_heads": int(self.num_heads),
            "depth": int(self.depth),
            "dropout": float(self.dropout),
            "visual_token_dim": int(self.visual_token_dim),
            "max_len": int(self.max_len),
        }

    def _prepare_token_tensors(
        self,
        token_ids: torch.Tensor,
        token_types: torch.Tensor,
        token_steps: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids = torch.as_tensor(token_ids)
        types = torch.as_tensor(token_types)
        steps = torch.as_tensor(token_steps)
        mask = torch.as_tensor(token_mask)
        if ids.ndim != 2:
            raise ValueError(
                f"token_ids must have shape [B, L], got {tuple(ids.shape)}"
            )
        expected = tuple(ids.shape)
        for name, tensor in (
            ("token_types", types), ("token_steps", steps), ("token_mask", mask)
        ):
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, got {tuple(tensor.shape)}"
                )
        device = self.token_embedding.device
        ids = ids.to(device=device, dtype=torch.long)
        types = types.to(device=device, dtype=torch.long)
        steps = steps.to(device=device, dtype=torch.long)
        mask = mask.to(device=device, dtype=torch.bool)
        if ids.numel():
            if int(ids.min()) < 0 or int(ids.max()) >= self.vocab_size:
                raise ValueError(
                    f"token_ids must be in [0, {self.vocab_size}), got range "
                    f"[{int(ids.min())}, {int(ids.max())}]"
                )
            if int(types.min()) < 0 or int(types.max()) >= self.num_field_types:
                raise ValueError(
                    f"token_types must be in [0, {self.num_field_types}), got range "
                    f"[{int(types.min())}, {int(types.max())}]"
                )
            if int(steps.min()) < 0 or int(steps.max()) >= self.max_steps:
                raise ValueError(
                    f"token_steps must be in [0, {self.max_steps}), got range "
                    f"[{int(steps.min())}, {int(steps.max())}]"
                )
        return ids, types, steps, mask

    def _encode_semantic(
        self,
        token_ids: torch.Tensor,
        token_types: torch.Tensor,
        token_steps: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        qwen_tokens = self.token_embedding[token_ids]
        semantic = self.qwen_proj(self.qwen_norm(qwen_tokens))
        semantic = semantic + self.token_type_embedding(token_types)
        semantic = semantic + self.step_embedding(token_steps)
        # Zeroing masked positions makes padding harmless even for callers that
        # use the semantic tensor outside this module's masked forward.
        semantic = semantic * token_mask.unsqueeze(-1).to(dtype=semantic.dtype)
        return semantic

    def encode_condition_tokens(
        self,
        token_ids: torch.Tensor,
        token_types: torch.Tensor,
        token_steps: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return semantic tokens ``[B, L, embed_dim]``; padded positions are 0."""
        ids, types, steps, mask = self._prepare_token_tensors(
            token_ids, token_types, token_steps, token_mask
        )
        return self._encode_semantic(ids, types, steps, mask)

    def forward(
        self,
        visual_tokens: torch.Tensor,
        token_ids: torch.Tensor,
        token_types: torch.Tensor,
        token_steps: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pooled task embedding ``[B, embed_dim]`` from visual + token memory."""
        visual = torch.as_tensor(visual_tokens)
        if visual.ndim != 3:
            raise ValueError(
                f"visual_tokens must have shape [B, N, D], got {tuple(visual.shape)}"
            )
        if int(visual.shape[-1]) != self.visual_token_dim:
            raise ValueError(
                f"visual_tokens last dimension must be {self.visual_token_dim}, "
                f"got {int(visual.shape[-1])}"
            )
        ids, types, steps, mask = self._prepare_token_tensors(
            token_ids, token_types, token_steps, token_mask
        )
        batch = int(visual.shape[0])
        if int(ids.shape[0]) != batch:
            raise ValueError(
                f"visual_tokens batch {batch} does not match token batch "
                f"{int(ids.shape[0])}"
            )
        device = self.token_embedding.device
        if visual.device != device:
            visual = visual.to(device=device)

        semantic = self._encode_semantic(ids, types, steps, mask)
        if self.visual_norm is not None and self.visual_proj is not None:
            visual = self.visual_proj(self.visual_norm(visual))

        # Keep visual and semantic memory in the same dtype (visual tokens may
        # be bf16 under autocast while LayerNorm/embedding outputs are fp32).
        memory_dtype = visual.dtype
        visual = visual.to(dtype=memory_dtype)
        semantic = semantic.to(dtype=memory_dtype)
        memory = torch.cat([visual, semantic], dim=1)

        padding = torch.cat(
            [
                torch.zeros(
                    (batch, int(visual.shape[1])), dtype=torch.bool, device=device
                ),
                ~mask,
            ],
            dim=1,
        )
        queries = self.queries.expand(batch, -1, -1).to(
            device=device, dtype=memory_dtype
        )
        for layer in self.layers:
            queries = layer(queries, memory, memory_key_padding_mask=padding)
        pooled = self.output_norm(queries).mean(dim=1)
        return self.output_proj(pooled)


# ---------------------------------------------------------------------------
# TCAPolicy wrapper
# ---------------------------------------------------------------------------


class TCAPolicy(nn.Module):
    """Roll-JEPA policy whose task embedding comes from token cross-attention."""

    def __init__(
        self,
        base_model: nn.Module,
        conditioner: TokenCrossAttentionConditioner,
        token_table: ConditionTokenTable,
        camera_names: Sequence[str] = ("robot0_eye_in_hand",),
        history_len: int = 1,
    ) -> None:
        super().__init__()
        if int(base_model.embed_dim) != int(conditioner.embed_dim):
            raise ValueError(
                f"Conditioner outputs {conditioner.embed_dim}-d vectors but "
                f"Roll-JEPA expects {base_model.embed_dim}-d task embeddings"
            )
        if int(token_table.vocab_size) != int(conditioner.vocab_size) or int(
            token_table.qwen_dim
        ) != int(conditioner.qwen_dim):
            raise ValueError(
                "Token table embedding shape does not match the conditioner: "
                f"table=({token_table.vocab_size}, {token_table.qwen_dim}), "
                f"conditioner=({conditioner.vocab_size}, {conditioner.qwen_dim})"
            )
        if dict(token_table.field_types) != dict(conditioner.field_types):
            raise ValueError(
                "Token table field_types must match the conditioner's field_types"
            )
        if int(token_table.max_steps) != int(conditioner.max_steps):
            raise ValueError(
                f"Token table max_steps ({token_table.max_steps}) must equal the "
                f"conditioner max_steps ({conditioner.max_steps})"
            )
        history_len = _positive_int(history_len, "history_len")
        camera_names = tuple(str(name) for name in camera_names)
        base_cameras = getattr(base_model, "num_cameras", None)
        if base_cameras is not None and len(camera_names) != int(base_cameras):
            raise ValueError(
                f"camera_names has {len(camera_names)} entries but base model "
                f"expects {base_cameras} camera views"
            )

        self.base_model = base_model
        self.conditioner = conditioner
        self.token_table = token_table
        self.camera_names = camera_names
        self.history_len = history_len

    @property
    def embed_dim(self) -> int:
        return int(self.base_model.embed_dim)

    @property
    def device(self) -> torch.device:
        return next(self.base_model.parameters()).device

    def tokenize_conditions(
        self,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
        device: str | torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        return self.token_table.vectorize(
            conditions, device=self.device if device is None else device
        )

    def encode_conditions(
        self,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Return semantic tokens ``[B, L, embed_dim]`` before cross-attention."""
        tokens = self.tokenize_conditions(conditions, device=device)
        return self.conditioner.encode_condition_tokens(**tokens)

    def encode_task_embedding(
        self,
        visual_tokens: torch.Tensor,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Return the pooled task embedding ``[B, embed_dim]`` for given visual tokens."""
        tokens = self.token_table.vectorize(
            conditions,
            device=visual_tokens.device if device is None else device,
        )
        return self.conditioner(visual_tokens, **tokens)

    def _encode_conditioning(
        self,
        pixel_values: torch.Tensor,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_tensor(pixel_values):
            raise TypeError("pixel_values must be a torch.Tensor")
        if pixel_values.ndim == 5:
            pixel_values = pixel_values.unsqueeze(1)
        if pixel_values.ndim != 6:
            raise ValueError(
                "pixel_values must have shape [B, T, C, 3, H, W] or [B, C, 3, H, W], "
                f"got {tuple(pixel_values.shape)}"
            )
        batch, frames, cameras, channels, _, _ = pixel_values.shape
        if channels != 3:
            raise ValueError(f"pixel_values must have 3 RGB channels, got {channels}")
        if frames != 1:
            raise ValueError(
                f"TCAPolicy supports a single current frame (T=1), got T={frames}"
            )
        if self.history_len != 1:
            raise ValueError(
                f"history_len={self.history_len} is not supported by the frozen "
                "action head; use history_len=1"
            )
        base_cameras = getattr(self.base_model, "num_cameras", None)
        if base_cameras is not None and int(cameras) != int(base_cameras):
            raise ValueError(
                f"pixel_values has {cameras} camera views but base model expects "
                f"{base_cameras}"
            )

        device = self.device
        if pixel_values.device != device:
            pixel_values = pixel_values.to(device)
        flat = pixel_values[:, 0]  # [B, C, 3, H, W]

        # Visual tokens: the adapter expects already-normalized float pixels.
        normalized = self.base_model.normalize_pixel_values(flat)
        visual_tokens = self.base_model.online_encoder.encode_tokens(
            normalized.flatten(0, 1)
        )
        if cameras > 1:
            visual_tokens = visual_tokens.reshape(
                batch, cameras * int(visual_tokens.shape[1]), int(visual_tokens.shape[2])
            )

        # Pooled features: base_model.encode normalizes uint8 pixels internally.
        features = self.base_model.encode(flat)
        tokens = self.token_table.vectorize(conditions, device=features.device)
        if int(tokens["token_ids"].shape[0]) != batch:
            raise ValueError(
                f"Got {int(tokens['token_ids'].shape[0])} conditions for a batch of "
                f"{batch} samples"
            )
        task_embedding = self.conditioner(visual_tokens, **tokens)
        return features, task_embedding

    def predict_action(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
    ) -> torch.Tensor:
        """Return normalized action chunks ``[B, chunk, action_dim]``."""
        features, task_embedding = self._encode_conditioning(pixel_values, conditions)
        if state is not None:
            state = torch.as_tensor(state)
            if state.device != features.device:
                state = state.to(features.device)
        return self.base_model.predict_action(
            features, state, task_embedding=task_embedding
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition] | StructuredCondition,
        action_sequence: torch.Tensor | None = None,
        task_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Prediction dictionary compatible with ``CNNBPTTPolicy.forward``.

        ``task_ids`` is accepted only for API parity; the wrapper always uses
        the structured conditions.
        """
        del task_ids
        features, task_embedding = self._encode_conditioning(pixel_values, conditions)
        if state is not None:
            state = torch.as_tensor(state)
            if state.device != features.device:
                state = state.to(features.device)
        if action_sequence is not None:
            action_sequence = torch.as_tensor(action_sequence)
            if action_sequence.device != features.device:
                action_sequence = action_sequence.to(features.device)
        return self.base_model.predict(
            features,
            state,
            action_sequence=action_sequence,
            task_embedding=task_embedding,
        )

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.base_model.denormalize_action(action)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def _base_config_for_checkpoint(config: Any) -> dict[str, Any]:
    if OmegaConf.is_config(config):
        container = OmegaConf.to_container(config, resolve=True)
    elif isinstance(config, Mapping):
        container = copy.deepcopy(dict(config))
    else:
        raise TypeError(
            "base model config must be an OmegaConf config or a mapping, got "
            f"{type(config).__name__}"
        )
    if not isinstance(container, dict):
        raise ValueError("base model config did not convert to a mapping")
    container = dict(container)
    model_config = dict(container.get("model") or {})
    vision_config = dict(model_config.get("vision_encoder") or {})
    # Never download ImageNet weights when a checkpoint is reconstructed; the
    # saved state dict contains every backbone tensor.
    vision_config["pretrained"] = False
    model_config["vision_encoder"] = vision_config
    container["model"] = model_config
    dataset_config = dict(container.get("dataset") or {})
    norm_stats_path = dataset_config.get("norm_stats_path")
    if norm_stats_path is None:
        raise ValueError(
            "base model config must contain dataset.norm_stats_path so the TCA "
            "checkpoint is self-contained"
        )
    dataset_config["norm_stats_path"] = str(norm_stats_path)
    container["dataset"] = dataset_config
    return container


def save_tca_checkpoint(
    path: str | Path,
    policy: TCAPolicy,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a self-contained TCA policy checkpoint.

    The payload contains the base task names and OmegaConf-compatible config,
    the full ``CNNBPTTPolicy`` state dict, the conditioner config/state (which
    includes the frozen ``token_embedding`` buffer) and the token-table lookup
    metadata needed to rebuild the tokenizer at load time.
    """
    base_model = policy.base_model
    conditioner = policy.conditioner
    token_table = policy.token_table
    if int(token_table.vocab_size) != int(conditioner.vocab_size) or int(
        token_table.qwen_dim
    ) != int(conditioner.qwen_dim):
        raise ValueError(
            "Cannot save: token table and conditioner embedding shapes disagree"
        )
    if int(token_table.max_steps) != int(conditioner.max_steps):
        raise ValueError(
            "Cannot save: token table and conditioner max_steps disagree"
        )
    if dict(token_table.field_types) != dict(conditioner.field_types):
        raise ValueError(
            "Cannot save: token table and conditioner field_types disagree"
        )

    base_config = _base_config_for_checkpoint(base_model.config)
    conditioner_config = conditioner.config_dict()
    # The tokenizer actually used at inference is the table attached to the
    # policy; make its metadata authoritative for reconstructing the table.
    conditioner_config.update(
        {
            "vocab_size": int(token_table.vocab_size),
            "qwen_dim": int(token_table.qwen_dim),
            "text_to_indices": {
                key: list(value) for key, value in token_table.text_to_indices.items()
            },
            "unk_indices": list(token_table.unk_indices),
            "field_types": dict(token_table.field_types),
            "max_steps": int(token_table.max_steps),
            "max_len": int(token_table.max_len),
        }
    )

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": TCA_CHECKPOINT_FORMAT,
        "version": TCA_CHECKPOINT_VERSION,
        "base_task_names": list(base_model.task_names),
        "base_config": base_config,
        "base_model_state_dict": _cpu_state_dict(base_model),
        "conditioner_config": conditioner_config,
        "conditioner_state_dict": _cpu_state_dict(conditioner),
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, destination)
    return destination


def load_tca_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    norm_stats_path: str | Path | None = None,
) -> tuple[Any, TCAPolicy, dict[str, Any]]:
    """Load a self-contained TCA checkpoint and return ``(config, policy, metadata)``.

    The base policy is rebuilt with ``models.policy.create_jepa_model`` and
    loaded strictly; the conditioner is reconstructed from its saved config and
    state dict (including the frozen ``token_embedding`` buffer); the token
    table is rebuilt from the loaded conditioner. The returned policy is in
    eval mode on ``device``.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != TCA_CHECKPOINT_FORMAT:
        raise ValueError("Not a Roll-JEPA TCA checkpoint")
    if payload.get("version") != TCA_CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported TCA checkpoint version: {payload.get('version')!r}; "
            f"expected {TCA_CHECKPOINT_VERSION}"
        )
    required = (
        "base_task_names",
        "base_config",
        "base_model_state_dict",
        "conditioner_config",
        "conditioner_state_dict",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"TCA checkpoint is missing keys: {missing}")

    raw_config = payload["base_config"]
    if OmegaConf.is_config(raw_config):
        raw_config = OmegaConf.to_container(raw_config, resolve=True)
    config = OmegaConf.create(raw_config)
    if norm_stats_path is not None:
        config.dataset.norm_stats_path = str(norm_stats_path)
    stats_path = Path(str(config.dataset.norm_stats_path)).expanduser()
    if not stats_path.is_absolute() and not stats_path.exists():
        candidate = PROJECT_ROOT / stats_path
        if candidate.exists():
            config.dataset.norm_stats_path = str(candidate.resolve())
    config.model.vision_encoder.pretrained = False

    task_names = list(payload["base_task_names"])
    base_model = create_jepa_model(
        config, task_names, config.dataset.norm_stats_path
    )
    missing_keys, unexpected_keys = base_model.load_state_dict(
        payload["base_model_state_dict"], strict=True
    )
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Base model mismatch: missing={missing_keys[:5]} "
            f"unexpected={unexpected_keys[:5]}"
        )
    target_device = torch.device(device)
    base_model.to(device=target_device, dtype=torch.float32).eval()

    raw_conditioner_config = payload["conditioner_config"]
    if OmegaConf.is_config(raw_conditioner_config):
        raw_conditioner_config = OmegaConf.to_container(
            raw_conditioner_config, resolve=True
        )
    conditioner_config = dict(raw_conditioner_config)
    conditioner_config.pop("embedding", None)
    if "vocab_size" not in conditioner_config or "qwen_dim" not in conditioner_config:
        raise ValueError(
            "conditioner_config must contain vocab_size and qwen_dim so the "
            "token_embedding placeholder can be constructed"
        )
    placeholder = torch.zeros(
        (
            int(conditioner_config["vocab_size"]),
            int(conditioner_config["qwen_dim"]),
        ),
        dtype=torch.float32,
    )
    conditioner = TokenCrossAttentionConditioner(
        embedding=placeholder, **conditioner_config
    )
    missing_keys, unexpected_keys = conditioner.load_state_dict(
        payload["conditioner_state_dict"], strict=True
    )
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Conditioner mismatch: missing={missing_keys[:5]} "
            f"unexpected={unexpected_keys[:5]}"
        )
    conditioner.to(device=target_device, dtype=torch.float32).eval()

    token_table = ConditionTokenTable(
        embedding=conditioner.token_embedding.detach().to(dtype=torch.float32, device="cpu"),
        text_to_indices=conditioner.text_to_indices,
        unk_indices=conditioner.unk_indices,
        field_types=conditioner.field_types,
        max_steps=conditioner.max_steps,
        max_len=int(getattr(conditioner, "max_len", DEFAULT_MAX_LEN)),
    )
    raw_camera_names = config.dataset.get("camera_names", None)
    if raw_camera_names is None:
        raw_camera_names = ["robot0_eye_in_hand"]
    if isinstance(raw_camera_names, str):
        raw_camera_names = [raw_camera_names]
    camera_names = tuple(str(name) for name in raw_camera_names)
    policy = TCAPolicy(
        base_model,
        conditioner,
        token_table,
        camera_names=camera_names,
        history_len=1,
    )
    policy.eval()
    metadata = payload.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
    return config, policy, metadata


__all__ = [
    "ConditionTokenTable",
    "DEFAULT_FIELD_TYPES",
    "PROJECT_ROOT",
    "TCA_CHECKPOINT_FORMAT",
    "TCA_CHECKPOINT_VERSION",
    "TCAPolicy",
    "TokenCrossAttentionConditioner",
    "load_tca_checkpoint",
    "save_tca_checkpoint",
]
