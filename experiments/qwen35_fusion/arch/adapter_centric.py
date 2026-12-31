"""Adapter-centric architecture for Qwen + Roll-JEPA.

This module turns the module-responsibility split into concrete architecture:

* **Frozen visual backbone** -- the ResNet-18 weights stay frozen and supply a
  general-purpose visual representation.
* **Visual adapter** -- the *primary transfer module*.  The optional
  :class:`ConditionedVisualAdapter` extends the existing
  :class:`ConcatSelfAttentionAdapter` with task-conditioned FiLM on the
  projected layer4 tokens, a condition-derived query offset and learned 2D
  positional embeddings.  All new parameters are zero-initialized, so at
  initialization the adapter is *exactly* the original adapter.
* **Action MLP** -- the *stable-gain module*.  The pretrained action MLP can be
  kept frozen and augmented with a small zero-initialized, gated residual
  (:class:`StableActionResidual`).  The residual receives the same 775-d MLP
  input as the base action head and outputs a bounded correction in normalized
  action space.  Full-head fine-tuning and a frozen head remain available as
  controlled baselines.

The wrapper keeps the original ``CNNBPTTPolicy`` intact (including its task-ID
inference path) and only changes inference for the new policy.  See
``ADAPTER_CENTRIC_ARCH.md`` for the experimental protocol and results.

Checkpoint format
-----------------
``save_adapter_centric_checkpoint`` writes ``format="roll_jepa_adapter_centric"``,
``version=1`` and::

    adapter_mode, action_mode
    base_config (pretrained=False), base_task_names, base_model_state_dict
    encoder_config, encoder_state_dict
    visual_adapter_config, visual_adapter_state_dict      # conditioned only
    action_residual_config, action_residual_state_dict    # residual only
    task_names, labels, metadata
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import torch
from omegaconf import OmegaConf
from torch import nn

from models.policy import create_jepa_model

from ..interface import create_condition_encoder
from ..schema import SCHEMA_VERSION, StructuredCondition

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ADAPTER_CENTRIC_CHECKPOINT_FORMAT = "roll_jepa_adapter_centric"
ADAPTER_CENTRIC_VERSION = 1
ADAPTER_MODES = ("base", "conditioned")
ACTION_MODES = ("full", "residual", "lowrank", "frozen")
_WRIST_CAMERA = "robot0_eye_in_hand"
_ACTION_PREFIXES = ("action_mlp", "action_output_norm", "action_output")


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu()
        for key, value in module.state_dict().items()
    }


def _load_state_strict(module: nn.Module, state: Mapping[str, torch.Tensor], name: str) -> None:
    missing, unexpected = module.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"{name} mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )


def _serialize_labels(labels: Mapping[str, Any]) -> dict[str, Any]:
    serialized: dict[str, Any] = {}
    for name, condition in labels.items():
        if isinstance(condition, StructuredCondition):
            serialized[str(name)] = condition.to_dict()
        elif isinstance(condition, Mapping) and "steps" in condition:
            serialized[str(name)] = dict(condition)
        else:
            raise TypeError(
                f"labels[{name!r}] must be a StructuredCondition or a condition dict"
            )
    return serialized


class ConditionedVisualAdapter(nn.Module):
    """Task-conditioned spatial extension of the base 1-query visual adapter.

    The original adapter projects frozen layer4 tokens to ``embed_dim`` and
    applies a transformer over ``[query_tokens; visual_tokens]``.  This class
    keeps those exact modules and adds three zero-initialized pathways:

    * learned per-token positional embeddings for the ``7x7`` layer4 grid,
    * FiLM (scale/shift) on the projected visual tokens derived from the Qwen
      condition embedding,
    * an additive offset for the learnable query token(s), also derived from
      the condition.

    With the new parameters at their initialization values, ``forward`` is
    numerically identical to the wrapped base adapter (for a single query).
    """

    def __init__(
        self,
        *,
        query_num: int,
        embed_dim: int,
        feature_dim: int,
        condition_dim: int,
        hidden_dim: int = 256,
        max_position_tokens: int = 49,
        dropout: float = 0.0,
        use_position: bool = True,
        use_film: bool = True,
        use_query: bool = True,
    ) -> None:
        super().__init__()
        if query_num <= 0 or embed_dim <= 0 or feature_dim <= 0 or condition_dim <= 0:
            raise ValueError("query_num, embed_dim, feature_dim and condition_dim must be positive")
        if hidden_dim <= 0 or max_position_tokens <= 0:
            raise ValueError("hidden_dim and max_position_tokens must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.query_num = int(query_num)
        self.embed_dim = int(embed_dim)
        self.feature_dim = int(feature_dim)
        self.condition_dim = int(condition_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_position_tokens = int(max_position_tokens)
        self.dropout = float(dropout)
        self.use_position = bool(use_position)
        self.use_film = bool(use_film)
        self.use_query = bool(use_query)
        # Populated by ``from_base``.  Defining them here as None makes the
        # module's state-dict layout explicit for introspection and tests.
        self.input_norm: nn.LayerNorm | None = None
        self.feature_proj: nn.Linear | None = None
        self.query_tokens: nn.Parameter | None = None
        self.self_attention: nn.TransformerEncoder | None = None
        self.norm: nn.LayerNorm | None = None
        if self.use_position:
            self.position_embedding = nn.Parameter(
                torch.zeros(1, self.max_position_tokens, self.embed_dim)
            )
        else:
            self.register_parameter("position_embedding", None)
        if self.use_film or self.use_query:
            self.condition_norm = nn.LayerNorm(self.condition_dim)
        else:
            self.condition_norm = None
        if self.use_film:
            self.condition_film = nn.Sequential(
                nn.Linear(self.condition_dim, self.hidden_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, 2 * self.embed_dim),
            )
        else:
            self.condition_film = None
        if self.use_query:
            self.condition_query = nn.Linear(
                self.condition_dim, self.query_num * self.embed_dim
            )
        else:
            self.condition_query = None
        self._zero_init_new_paths()

    def _zero_init_new_paths(self) -> None:
        if self.position_embedding is not None:
            nn.init.zeros_(self.position_embedding)
        if self.condition_film is not None:
            last_film = self.condition_film[-1]
            nn.init.zeros_(last_film.weight)
            nn.init.zeros_(last_film.bias)
        if self.condition_query is not None:
            nn.init.zeros_(self.condition_query.weight)
            nn.init.zeros_(self.condition_query.bias)

    @classmethod
    def from_base(
        cls,
        base_adapter: nn.Module,
        *,
        condition_dim: int,
        hidden_dim: int = 256,
        max_position_tokens: int = 49,
        dropout: float = 0.0,
        use_position: bool = True,
        use_film: bool = True,
        use_query: bool = True,
    ) -> "ConditionedVisualAdapter":
        """Build a conditioned adapter that starts exactly at ``base_adapter``."""
        query_tokens = getattr(base_adapter, "query_tokens", None)
        if not isinstance(query_tokens, torch.Tensor) or query_tokens.ndim != 3:
            raise TypeError("base_adapter must expose query_tokens [1, query_num, embed_dim]")
        if not hasattr(base_adapter, "feature_proj") or not hasattr(base_adapter, "self_attention"):
            raise TypeError("base_adapter must be a ConcatSelfAttentionAdapter")
        obj = cls(
            query_num=int(query_tokens.shape[1]),
            embed_dim=int(query_tokens.shape[2]),
            feature_dim=int(base_adapter.feature_proj.in_features),
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            max_position_tokens=max_position_tokens,
            dropout=dropout,
            use_position=use_position,
            use_film=use_film,
            use_query=use_query,
        )
        # Copy, rather than share, the base modules: training the conditioned
        # adapter must not mutate the frozen base encoder stored alongside it.
        obj.input_norm = copy.deepcopy(base_adapter.input_norm)
        obj.feature_proj = copy.deepcopy(base_adapter.feature_proj)
        obj.query_tokens = nn.Parameter(query_tokens.detach().clone())
        obj.self_attention = copy.deepcopy(base_adapter.self_attention)
        obj.norm = copy.deepcopy(base_adapter.norm)
        obj._zero_init_new_paths()
        return obj

    def config_dict(self) -> dict[str, Any]:
        return {
            "query_num": self.query_num,
            "embed_dim": self.embed_dim,
            "feature_dim": self.feature_dim,
            "condition_dim": self.condition_dim,
            "hidden_dim": self.hidden_dim,
            "max_position_tokens": self.max_position_tokens,
            "dropout": self.dropout,
            "use_position": self.use_position,
            "use_film": self.use_film,
            "use_query": self.use_query,
        }

    def _apply_position_embedding(self, tokens: torch.Tensor) -> torch.Tensor:
        num_tokens = int(tokens.shape[1])
        if num_tokens > self.max_position_tokens:
            raise ValueError(
                f"Got {num_tokens} visual tokens but the adapter supports at most "
                f"{self.max_position_tokens}"
            )
        return tokens + self.position_embedding[:, :num_tokens].to(dtype=tokens.dtype)

    def forward(
        self, features: torch.Tensor, condition: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode layer4 tokens ``[B, N, feature_dim]`` into ``[B, embed_dim]``.

        ``condition`` is the Qwen condition embedding ``[B, condition_dim]``.
        Passing ``None`` reproduces the original adapter output at initialization
        and exposes the unmodulated path for diagnostics.
        """
        if features.ndim != 3:
            raise ValueError(f"Expected features [B, N, feature_dim], got {tuple(features.shape)}")
        expected_feature_dim = int(self.feature_proj.in_features)
        if int(features.shape[-1]) != expected_feature_dim:
            raise ValueError(
                f"Expected feature_dim={expected_feature_dim}, got {features.shape[-1]}"
            )
        batch = int(features.shape[0])
        projected = self.feature_proj(self.input_norm(features))
        if self.use_position:
            projected = self._apply_position_embedding(projected)
        queries = self.query_tokens.expand(batch, -1, -1)
        if condition is not None and (self.use_film or self.use_query):
            if condition.ndim != 2 or int(condition.shape[0]) != batch:
                raise ValueError(
                    f"Expected condition [B, condition_dim] with B={batch}, "
                    f"got {tuple(condition.shape)}"
                )
            if int(condition.shape[1]) != self.condition_dim:
                raise ValueError(
                    f"Expected condition_dim={self.condition_dim}, got {condition.shape[1]}"
                )
            cond = self.condition_norm(condition.to(dtype=projected.dtype))
            if self.use_film:
                film = self.condition_film(cond).to(dtype=projected.dtype)
                scale, shift = film.chunk(2, dim=-1)
                projected = projected * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
            if self.use_query:
                offset = self.condition_query(cond).to(dtype=queries.dtype)
                queries = queries + offset.reshape(batch, self.query_num, self.embed_dim)
        joined = torch.cat([queries, projected], dim=1)
        joined = self.self_attention(joined)
        pooled = self.norm(joined[:, : self.query_num])
        if self.query_num == 1:
            return pooled.squeeze(1)
        return pooled.mean(dim=1)


class StableActionResidual(nn.Module):
    """Small zero-initialized action correction for a frozen action MLP.

    Input is the same context vector as the base action MLP
    (visual feature + projected condition + normalized proprioception).  The
    output is added to the *normalized* base action chunk; the final layer is
    zero-initialized so the initial policy is exactly the base policy.  A
    learnable scalar gate lets the model decide how much correction to use.
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 256,
        mid_dim: int = 512,
        dropout: float = 0.0,
        init_gate: float = 1.0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or action_dim <= 0 or hidden_dim <= 0 or mid_dim <= 0:
            raise ValueError("input_dim, action_dim, hidden_dim and mid_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.input_dim = int(input_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.mid_dim = int(mid_dim)
        self.dropout = float(dropout)
        self.init_gate = float(init_gate)
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.fc1 = nn.Linear(self.input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.mid_dim)
        self.fc3 = nn.Linear(self.mid_dim, self.action_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout)
        self.gate = nn.Parameter(torch.tensor(self.init_gate, dtype=torch.float32))
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def config_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "mid_dim": self.mid_dim,
            "dropout": self.dropout,
            "init_gate": self.init_gate,
        }

    def forward(self, mlp_input: torch.Tensor) -> torch.Tensor:
        if mlp_input.ndim != 2 or int(mlp_input.shape[1]) != self.input_dim:
            raise ValueError(
                f"Expected mlp_input [B, {self.input_dim}], got {tuple(mlp_input.shape)}"
            )
        hidden = self.drop(self.act(self.fc1(self.input_norm(mlp_input))))
        hidden = self.drop(self.act(self.fc2(hidden)))
        return self.gate * self.fc3(hidden)


class StableActionAdapter(nn.Module):
    """Low-rank residual adapter for a frozen action MLP (stable gain module).

    Unlike :class:`StableActionResidual`, which is a parallel small action head,
    this module adapts the *inside* of the frozen action MLP in two places:

    1. a low-rank residual on the normalized hidden features
       (``h -> h + up(gelu(down(h)))``), whose change is propagated through the
       frozen final ``action_output`` layer;
    2. a low-rank residual on the final normalized action output.

    The up-projections are zero-initialized, so with a single gate initialized
    to 1 the initial policy is exactly the base action MLP.  Only ~103k
    parameters are introduced (rank 32, hidden 1024), in contrast to the 3.0M
    full action head; the base MLP weights are never modified.
    """

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        *,
        rank: int = 32,
        dropout: float = 0.0,
        init_gate: float = 1.0,
        use_hidden: bool = True,
        use_output: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or action_dim <= 0 or rank <= 0:
            raise ValueError("hidden_dim, action_dim and rank must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not (use_hidden or use_output):
            raise ValueError("at least one of use_hidden/use_output must be True")
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.rank = int(rank)
        self.dropout = float(dropout)
        self.init_gate = float(init_gate)
        self.use_hidden = bool(use_hidden)
        self.use_output = bool(use_output)
        if self.use_hidden:
            self.hidden_down = nn.Linear(self.hidden_dim, self.rank)
            self.hidden_up = nn.Linear(self.rank, self.hidden_dim)
        else:
            self.hidden_down = None
            self.hidden_up = None
        if self.use_output:
            self.out_down = nn.Linear(self.hidden_dim, self.rank)
            self.out_up = nn.Linear(self.rank, self.action_dim)
        else:
            self.out_down = None
            self.out_up = None
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout)
        self.gate = nn.Parameter(torch.tensor(self.init_gate, dtype=torch.float32))
        if self.hidden_up is not None:
            nn.init.zeros_(self.hidden_up.weight)
            nn.init.zeros_(self.hidden_up.bias)
        if self.out_up is not None:
            nn.init.zeros_(self.out_up.weight)
            nn.init.zeros_(self.out_up.bias)

    def config_dict(self) -> dict[str, Any]:
        return {
            "hidden_dim": self.hidden_dim,
            "action_dim": self.action_dim,
            "rank": self.rank,
            "dropout": self.dropout,
            "init_gate": self.init_gate,
            "use_hidden": self.use_hidden,
            "use_output": self.use_output,
        }

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(adapted_hidden, output_delta)`` for normalized hidden features."""
        if hidden.ndim != 2 or int(hidden.shape[1]) != self.hidden_dim:
            raise ValueError(
                f"Expected hidden [B, {self.hidden_dim}], got {tuple(hidden.shape)}"
            )
        adapted_hidden = hidden
        if self.use_hidden:
            delta_hidden = self.hidden_up(self.drop(self.act(self.hidden_down(hidden))))
            adapted_hidden = hidden + self.gate * delta_hidden
        if self.use_output:
            delta_action = self.out_up(
                self.drop(self.act(self.out_down(adapted_hidden)))
            )
            delta_action = self.gate * delta_action
        else:
            delta_action = hidden.new_zeros((hidden.shape[0], self.action_dim))
        return adapted_hidden, delta_action


class AdapterCentricPolicy(nn.Module):
    """Policy wrapper implementing adapter-first visual/action adaptation.

    ``base_model`` is the untouched :class:`CNNBPTTPolicy`; the wrapper computes
    the Qwen condition embedding, optionally encodes the current wrist image
    through a :class:`ConditionedVisualAdapter`, and optionally adds a
    :class:`StableActionResidual` to the base action head's normalized output.
    The original backbone, task-ID embeddings, task projection and
    future-feature branch stay intact for compatibility.
    """

    camera_names = (_WRIST_CAMERA,)
    history_len = 1

    def __init__(
        self,
        base_model: nn.Module,
        condition_encoder: nn.Module,
        *,
        adapter_mode: str = "base",
        action_mode: str = "frozen",
        visual_adapter: nn.Module | None = None,
        action_residual: nn.Module | None = None,
        action_adapter: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if adapter_mode not in ADAPTER_MODES:
            raise ValueError(f"Unknown adapter_mode {adapter_mode!r}; choose from {ADAPTER_MODES}")
        if action_mode not in ACTION_MODES:
            raise ValueError(f"Unknown action_mode {action_mode!r}; choose from {ACTION_MODES}")
        if adapter_mode == "conditioned" and visual_adapter is None:
            raise ValueError("adapter_mode='conditioned' requires a visual_adapter")
        if adapter_mode == "base" and visual_adapter is not None:
            raise ValueError("adapter_mode='base' must not receive a visual_adapter")
        if action_mode == "residual" and action_residual is None:
            raise ValueError("action_mode='residual' requires an action_residual")
        if action_mode != "residual" and action_residual is not None:
            raise ValueError("action_residual is only valid with action_mode='residual'")
        if action_mode == "lowrank" and action_adapter is None:
            raise ValueError("action_mode='lowrank' requires an action_adapter")
        if action_mode != "lowrank" and action_adapter is not None:
            raise ValueError("action_adapter is only valid with action_mode='lowrank'")
        self.base_model = base_model
        self.condition_encoder = condition_encoder
        self.adapter_mode = adapter_mode
        self.action_mode = action_mode
        self.visual_adapter = visual_adapter
        self.action_residual = action_residual
        self.action_adapter = action_adapter

    @property
    def embed_dim(self) -> int:
        return int(self.base_model.embed_dim)

    @property
    def device(self) -> torch.device:
        return self.condition_encoder.device

    @staticmethod
    def _current_frame(pixel_values: torch.Tensor) -> torch.Tensor:
        """Select the current wrist frame from supported input layouts.

        Accepted layouts (wrist-only, history length 1):
        ``[B, 3, H, W]``; ``[B, C=1, 3, H, W]``; and
        ``[B, T, C=1, 3, H, W]`` (only the last frame is used).
        """
        if pixel_values.ndim == 4:
            return pixel_values
        if pixel_values.ndim == 5:
            if int(pixel_values.shape[1]) != 1:
                raise ValueError(
                    "Expected a single wrist camera [B, 1, 3, H, W], got "
                    f"{tuple(pixel_values.shape)}"
                )
            return pixel_values[:, 0]
        if pixel_values.ndim == 6:
            if int(pixel_values.shape[2]) != 1:
                raise ValueError(
                    "Expected a single wrist camera [B, T, 1, 3, H, W], got "
                    f"{tuple(pixel_values.shape)}"
                )
            return pixel_values[:, -1, 0]
        raise ValueError(
            "Expected pixel_values with 4, 5 or 6 dims; got "
            f"{tuple(pixel_values.shape)}"
        )

    def encode_conditions(
        self,
        conditions: Sequence[StructuredCondition],
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        return self.condition_encoder.forward_conditions(
            conditions, device=device or self.device
        )

    def encode_visual(
        self,
        pixel_values: torch.Tensor,
        task_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the 384-d wrist feature, optionally via the conditioned adapter."""
        frame = self._current_frame(pixel_values)
        # ``normalize_pixel_values`` expects [B, cameras, 3, H, W] because the
        # ImageNet mean/std buffers are 5-D.  Keep the wrist camera axis for the
        # normalization and strip it afterwards for the encoder.
        normalized = self.base_model.normalize_pixel_values(frame.unsqueeze(1))[:, 0]
        if self.adapter_mode == "base":
            return self.base_model.online_encoder(normalized)
        if task_embedding is None:
            raise ValueError("conditioned adapter requires task_embedding")
        tokens = self.base_model.online_encoder._layer4_tokens(normalized)
        return self.visual_adapter(tokens, condition=task_embedding)

    def _action_from_features(
        self,
        features: torch.Tensor,
        state: torch.Tensor | None,
        task_embedding: torch.Tensor,
    ) -> torch.Tensor:
        if self.action_mode == "lowrank":
            # Run the frozen action MLP once and route its normalized hidden
            # through the low-rank adapter.  This avoids evaluating the base
            # action head twice.
            mlp_input = self.base_model._prepare_mlp_input(
                features, state, task_embedding=task_embedding
            )
            hidden = self.base_model.action_output_norm(
                self.base_model.action_mlp(mlp_input)
            )
            adapted_hidden, delta = self.action_adapter(hidden)
            action = self.base_model.action_output(adapted_hidden) + delta
            return action.reshape(
                features.shape[0],
                self.base_model.action_chunk_size,
                self.base_model.action_dim,
            )
        action = self.base_model.predict_action(
            features, state, task_embedding=task_embedding
        )
        if self.action_mode == "residual":
            mlp_input = self.base_model._prepare_mlp_input(
                features, state, task_embedding=task_embedding
            )
            delta = self.action_residual(mlp_input).reshape_as(action)
            action = action + delta.to(dtype=action.dtype)
        return action

    def predict_action(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
    ) -> torch.Tensor:
        """Return normalized action chunks ``[B, chunk, action_dim]``."""
        task_embedding = self.encode_conditions(
            conditions, device=pixel_values.device
        )
        features = self.encode_visual(pixel_values, task_embedding)
        return self._action_from_features(features, state, task_embedding)

    def forward_for_training(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
        *,
        future_pixel_values: torch.Tensor,
        future_state: torch.Tensor | None,
        action_sequence: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Training forward returning current action, next action and future prediction."""
        task_embedding = self.encode_conditions(
            conditions, device=pixel_values.device
        )
        features = self.encode_visual(pixel_values, task_embedding)
        future_features = self.encode_visual(future_pixel_values, task_embedding)
        action = self._action_from_features(features, state, task_embedding)
        next_action = self._action_from_features(future_features, future_state, task_embedding)
        future_features_prediction = self.base_model.predict_future_feature(
            features, action_sequence
        )
        return {
            "action": action,
            "next_action": next_action,
            "future_features": future_features,
            "future_features_prediction": future_features_prediction,
        }

    def forward(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
        action_sequence: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        task_embedding = self.encode_conditions(
            conditions, device=pixel_values.device
        )
        features = self.encode_visual(pixel_values, task_embedding)
        action = self._action_from_features(features, state, task_embedding)
        future_features = None
        if action_sequence is not None:
            future_features = self.base_model.predict_future_feature(
                features, action_sequence
            )
        return {"action": action, "future_features": future_features}

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.base_model.denormalize_action(action)


def build_adapter_centric_policy(
    config: Any,
    base_model: nn.Module,
    condition_encoder: nn.Module,
    *,
    adapter_mode: str = "base",
    action_mode: str = "frozen",
    adapter_kwargs: Mapping[str, Any] | None = None,
    residual_kwargs: Mapping[str, Any] | None = None,
    action_adapter_kwargs: Mapping[str, Any] | None = None,
) -> AdapterCentricPolicy:
    """Build a policy from a loaded base model and condition encoder."""
    del config  # kept for API symmetry; architecture comes from the base model
    if adapter_mode not in ADAPTER_MODES:
        raise ValueError(f"Unknown adapter_mode {adapter_mode!r}; choose from {ADAPTER_MODES}")
    if action_mode not in ACTION_MODES:
        raise ValueError(f"Unknown action_mode {action_mode!r}; choose from {ACTION_MODES}")
    visual_adapter = None
    if adapter_mode == "conditioned":
        kwargs = dict(adapter_kwargs or {})
        kwargs.setdefault("condition_dim", int(condition_encoder.embed_dim))
        visual_adapter = ConditionedVisualAdapter.from_base(
            base_model.online_encoder.adapter, **kwargs
        )
    action_residual = None
    if action_mode == "residual":
        kwargs = dict(residual_kwargs or {})
        kwargs.setdefault("input_dim", int(base_model.action_mlp_input_dim))
        kwargs.setdefault(
            "action_dim", int(base_model.action_chunk_size * base_model.action_dim)
        )
        action_residual = StableActionResidual(**kwargs)
    action_adapter = None
    if action_mode == "lowrank":
        kwargs = dict(action_adapter_kwargs or {})
        kwargs.setdefault(
            "hidden_dim", int(base_model.action_output.in_features)
        )
        kwargs.setdefault(
            "action_dim", int(base_model.action_chunk_size * base_model.action_dim)
        )
        action_adapter = StableActionAdapter(**kwargs)
    return AdapterCentricPolicy(
        base_model,
        condition_encoder,
        adapter_mode=adapter_mode,
        action_mode=action_mode,
        visual_adapter=visual_adapter,
        action_residual=action_residual,
        action_adapter=action_adapter,
    )


def select_adapter_centric_parameters(
    policy: AdapterCentricPolicy,
) -> dict[str, list[nn.Parameter]]:
    """Freeze everything and return the trainable groups by responsibility.

    Only three groups are ever trainable: the visual adapter, the condition
    interface, and the action module (full head or stable residual).  The
    ResNet-18 backbone, task embeddings, task projection and future-feature
    branch are always frozen.
    """
    if not isinstance(policy, AdapterCentricPolicy):
        raise TypeError("policy must be an AdapterCentricPolicy")
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    groups: dict[str, list[nn.Parameter]] = {}
    groups["interface"] = list(policy.condition_encoder.parameters())
    if policy.adapter_mode == "conditioned":
        groups["adapter"] = list(policy.visual_adapter.parameters())
    else:
        groups["adapter"] = list(policy.base_model.online_encoder.adapter.parameters())
    if policy.action_mode == "full":
        groups["action"] = [
            parameter
            for name, parameter in policy.base_model.named_parameters()
            if any(
                name == prefix or name.startswith(prefix + ".")
                for prefix in _ACTION_PREFIXES
            )
        ]
    if policy.action_mode == "residual":
        groups["residual"] = list(policy.action_residual.parameters())
    if policy.action_mode == "lowrank":
        groups["lowrank"] = list(policy.action_adapter.parameters())
    for parameters in groups.values():
        for parameter in parameters:
            parameter.requires_grad_(True)
    return groups


def save_adapter_centric_checkpoint(
    path: str | Path,
    policy: AdapterCentricPolicy,
    config: Any,
    *,
    task_names: Sequence[str],
    labels: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a self-contained adapter-centric checkpoint."""
    if not isinstance(policy, AdapterCentricPolicy):
        raise TypeError("policy must be an AdapterCentricPolicy")
    base_names = [str(name) for name in policy.base_model.task_names]
    container = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
    container.setdefault("model", {}).setdefault("vision_encoder", {})["pretrained"] = False
    payload: dict[str, Any] = {
        "format": ADAPTER_CENTRIC_CHECKPOINT_FORMAT,
        "version": ADAPTER_CENTRIC_VERSION,
        "schema_version": SCHEMA_VERSION,
        "adapter_mode": policy.adapter_mode,
        "action_mode": policy.action_mode,
        "base_config": container,
        "base_task_names": base_names,
        "task_names": [str(name) for name in task_names],
        "base_model_state_dict": _cpu_state_dict(policy.base_model),
        "encoder_config": dict(policy.condition_encoder.config_dict()),
        "encoder_state_dict": _cpu_state_dict(policy.condition_encoder),
        "labels": _serialize_labels(labels),
        "metadata": dict(metadata or {}),
    }
    if policy.visual_adapter is not None:
        payload["visual_adapter_config"] = policy.visual_adapter.config_dict()
        payload["visual_adapter_state_dict"] = _cpu_state_dict(policy.visual_adapter)
    if policy.action_residual is not None:
        payload["action_residual_config"] = policy.action_residual.config_dict()
        payload["action_residual_state_dict"] = _cpu_state_dict(policy.action_residual)
    if policy.action_adapter is not None:
        payload["action_adapter_config"] = policy.action_adapter.config_dict()
        payload["action_adapter_state_dict"] = _cpu_state_dict(policy.action_adapter)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination


def load_adapter_centric_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    norm_stats_path: str | Path | None = None,
) -> tuple[Any, AdapterCentricPolicy, dict[str, StructuredCondition], dict[str, Any]]:
    """Load ``(config, policy, labels, metadata)`` from an adapter-centric checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != ADAPTER_CENTRIC_CHECKPOINT_FORMAT:
        raise ValueError("Not a Roll-JEPA adapter-centric checkpoint")
    if payload.get("version") != ADAPTER_CENTRIC_VERSION:
        raise ValueError(
            f"Unsupported adapter-centric version: {payload.get('version')}"
        )
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema {payload.get('schema_version')!r} does not match "
            f"{SCHEMA_VERSION!r}"
        )
    adapter_mode = payload.get("adapter_mode")
    action_mode = payload.get("action_mode")
    if adapter_mode not in ADAPTER_MODES:
        raise ValueError(f"Invalid adapter_mode in checkpoint: {adapter_mode!r}")
    if action_mode not in ACTION_MODES:
        raise ValueError(f"Invalid action_mode in checkpoint: {action_mode!r}")

    config = OmegaConf.create(payload["base_config"])
    if norm_stats_path is not None:
        config.dataset.norm_stats_path = str(norm_stats_path)
    stats_path = Path(config.dataset.norm_stats_path).expanduser()
    if not stats_path.is_absolute():
        candidate = PROJECT_ROOT / stats_path
        if candidate.exists():
            config.dataset.norm_stats_path = str(candidate.resolve())
            stats_path = candidate.resolve()
    if not stats_path.exists():
        raise FileNotFoundError(f"Normalization stats not found: {stats_path}")
    config.model.vision_encoder.pretrained = False

    base_task_names = [str(name) for name in payload["base_task_names"]]
    base_model = create_jepa_model(
        config, base_task_names, config.dataset.norm_stats_path
    )
    _load_state_strict(base_model, payload["base_model_state_dict"], "Base model")

    encoder = create_condition_encoder(dict(payload["encoder_config"]))
    _load_state_strict(encoder, payload["encoder_state_dict"], "Condition encoder")

    visual_adapter = None
    if adapter_mode == "conditioned":
        adapter_config = payload.get("visual_adapter_config")
        adapter_state = payload.get("visual_adapter_state_dict")
        if adapter_config is None or adapter_state is None:
            raise ValueError(
                "Conditioned checkpoint is missing visual adapter config/state"
            )
        from_base_keys = (
            "condition_dim", "hidden_dim", "max_position_tokens", "dropout",
            "use_position", "use_film", "use_query",
        )
        visual_adapter = ConditionedVisualAdapter.from_base(
            base_model.online_encoder.adapter,
            **{key: adapter_config[key] for key in from_base_keys if key in adapter_config},
        )
        _load_state_strict(visual_adapter, adapter_state, "Conditioned visual adapter")

    action_residual = None
    if action_mode == "residual":
        residual_config = payload.get("action_residual_config")
        residual_state = payload.get("action_residual_state_dict")
        if residual_config is None or residual_state is None:
            raise ValueError("Residual checkpoint is missing action residual config/state")
        action_residual = StableActionResidual(**dict(residual_config))
        _load_state_strict(action_residual, residual_state, "Stable action residual")

    action_adapter = None
    if action_mode == "lowrank":
        adapter_config = payload.get("action_adapter_config")
        adapter_state = payload.get("action_adapter_state_dict")
        if adapter_config is None or adapter_state is None:
            raise ValueError("Low-rank checkpoint is missing action adapter config/state")
        action_adapter = StableActionAdapter(**dict(adapter_config))
        _load_state_strict(action_adapter, adapter_state, "Stable low-rank action adapter")

    policy = AdapterCentricPolicy(
        base_model,
        encoder,
        adapter_mode=adapter_mode,
        action_mode=action_mode,
        visual_adapter=visual_adapter,
        action_residual=action_residual,
        action_adapter=action_adapter,
    )
    policy.to(device=device, dtype=torch.float32).eval()
    # A freshly loaded checkpoint starts frozen; callers opt into training via
    # ``select_adapter_centric_parameters``.
    for parameter in policy.parameters():
        parameter.requires_grad_(False)

    labels_payload = payload.get("labels") or {}
    labels = {
        str(name): StructuredCondition.from_dict(entry)
        for name, entry in labels_payload.items()
    }
    metadata = dict(payload.get("metadata") or {})
    return config, policy, labels, metadata


__all__ = [
    "ADAPTER_CENTRIC_CHECKPOINT_FORMAT",
    "ADAPTER_CENTRIC_VERSION",
    "ADAPTER_MODES",
    "ACTION_MODES",
    "AdapterCentricPolicy",
    "ConditionedVisualAdapter",
    "StableActionAdapter",
    "StableActionResidual",
    "build_adapter_centric_policy",
    "load_adapter_centric_checkpoint",
    "save_adapter_centric_checkpoint",
    "select_adapter_centric_parameters",
]
