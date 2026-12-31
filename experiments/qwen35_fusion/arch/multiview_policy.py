"""Multi-view (wrist + agentview) and short-history fusion for complex-task generalization.

This module implements P1-A of ``experiments/qwen35_fusion/ARCHITECTURE_REVIEW.md``:
trainable fusion modules on top of the frozen wrist-only action-native
``CNNBPTTPolicy`` checkpoint. It is self-contained and deliberately leaves
``requires_grad`` flags untouched; the training entry point freezes the base
policy/condition encoder and optimizes the new modules.

New modules
-----------
``CrossViewFusion``
    Gated residual fusion of wrist and agentview features.
``TemporalFusion``
    GRU context over older frames plus a gated residual on the current frame.
``MultiViewPolicy`` / ``TemporalPolicy`` / ``MultiViewTemporalPolicy``
    Policy wrappers exposing one input convention::

        pixel_values: uint8 [B, T, C, 3, H, W]   # T <= history_len; 5-D [B, C, 3, H, W] == T=1
        state:        float [B, 7]               # whatever the base policy expects
        conditions:   Sequence[StructuredCondition] of length B

    ``predict_action`` returns normalized action chunks
    ``[B, action_chunk_size, action_dim]`` (``[B, 16, 7]`` for the supplied
    checkpoint) and ``denormalize_action`` delegates to the base policy.

Camera 0 is the wrist view and camera 1 the agentview for the default
``camera_names=("robot0_eye_in_hand", "agentview")``. When the configured names
are present they are matched by name, so a reversed tuple is also handled.

Initialization is an exact no-op on the wrist path: the final projection of
each fusion branch is zero-initialized, so ``fused == wrist_feature`` for
``CrossViewFusion`` and ``fused == history[:, -1]`` for ``TemporalFusion``.
Every wrapper therefore reproduces the frozen wrist-only policy on the current
frame at initialization. Set ``out_norm=True`` on a fusion module to apply an
extra output LayerNorm (``fused = LayerNorm(w + gate * delta)``).

Checkpoint format
-----------------
``save_multiview_checkpoint`` writes ``format="roll_jepa_multiview"``,
``version=1`` and::

    mode, base_config (pretrained=False), base_task_names, base_model_state_dict
    encoder_config, encoder_state_dict
    agentview_encoder_state_dict                  # multiview, multi_temporal
    fusion_config, fusion_state_dict              # CrossViewFusion or TemporalFusion
    temporal_fusion_config, temporal_fusion_state_dict   # multi_temporal only
    camera_names, history_len, labels, metadata

For ``mode="temporal"`` the ``fusion_*`` keys describe the ``TemporalFusion``
module; for the other modes they describe ``CrossViewFusion``.
``base_model_state_dict`` is strictly ``policy.base_model.state_dict()`` and
never contains the wrapper's extra modules.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Sequence

import torch
from omegaconf import OmegaConf
from torch import nn

from models.policy import create_jepa_model
from models.vision_encoder import create_vision_encoder

from ..interface import create_condition_encoder
from ..schema import SCHEMA_VERSION, StructuredCondition


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MULTIVIEW_CHECKPOINT_FORMAT = "roll_jepa_multiview"
MULTIVIEW_VERSION = 1
MULTIVIEW_MODES = ("multiview", "temporal", "multi_temporal")

_DEFAULT_CAMERAS = {
    "multiview": ("robot0_eye_in_hand", "agentview"),
    "temporal": ("robot0_eye_in_hand",),
    "multi_temporal": ("robot0_eye_in_hand", "agentview"),
}
_DEFAULT_HISTORY_LEN = {"multiview": 1, "temporal": 3, "multi_temporal": 3}
_WRIST_CAMERA = "robot0_eye_in_hand"
_AGENT_CAMERA = "agentview"
_FUSION_TYPES = {}


def _validate_mode(mode: str) -> str:
    if mode not in MULTIVIEW_MODES:
        raise ValueError(
            f"Unknown multi-view mode {mode!r}; choose from {list(MULTIVIEW_MODES)}"
        )
    return mode


def _has_agent_view(mode: str) -> bool:
    return mode in ("multiview", "multi_temporal")


def _has_temporal_fusion(mode: str) -> bool:
    return mode in ("temporal", "multi_temporal")


def _expected_cameras(mode: str) -> int:
    return 2 if _has_agent_view(mode) else 1


def _resolve_camera_indices(camera_names: Sequence[str], expected: int):
    names = tuple(str(name) for name in camera_names)
    if len(names) != expected:
        raise ValueError(
            f"Expected {expected} camera name(s) for this policy, got {names}"
        )
    wrist_index = names.index(_WRIST_CAMERA) if _WRIST_CAMERA in names else 0
    if expected == 1:
        return 0, None
    agent_index = names.index(_AGENT_CAMERA) if _AGENT_CAMERA in names else 1
    if wrist_index == agent_index:
        raise ValueError(
            f"camera_names must identify distinct wrist and agentview views, got {names}"
        )
    return wrist_index, agent_index


def _reference_device_dtype(base_model: nn.Module) -> tuple[torch.device, torch.dtype]:
    for module_name in ("online_encoder", "action_output"):
        module = getattr(base_model, module_name, None)
        if isinstance(module, nn.Module):
            parameter = next(module.parameters(), None)
            if parameter is not None:
                return parameter.device, parameter.dtype
    parameter = next(base_model.parameters())
    return parameter.device, parameter.dtype


def _align_module(module: nn.Module, base_model: nn.Module) -> nn.Module:
    device, dtype = _reference_device_dtype(base_model)
    return module.to(device=device, dtype=dtype)


def _optional_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(key, default)
    try:
        return getattr(config, key)
    except (AttributeError, KeyError, TypeError):
        return default


def _cpu_state_dict(module: Any) -> dict[str, torch.Tensor]:
    if not hasattr(module, "state_dict"):
        raise TypeError(
            f"Expected an nn.Module with state_dict(), got {type(module).__name__}"
        )
    return {
        key: value.detach().to("cpu").clone()
        for key, value in module.state_dict().items()
    }


def _load_state_strict(module: nn.Module, state_dict: Mapping[str, torch.Tensor], name: str):
    missing, unexpected = module.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"{name} mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )


class CrossViewFusion(nn.Module):
    """Gated residual fusion of a wrist and an agentview feature.

    ``fused = wrist + gate * delta(agent)`` with
    ``delta = proj(GELU(LN(agent)))`` and ``gate = sigmoid(gate_mlp([LN(wrist), LN(agent)]))``.
    The final ``agent_out`` projection is zero-initialized, so at
    initialization ``fused == wrist`` exactly.  With ``out_norm=True`` an extra
    LayerNorm is applied to the residual sum instead.

    Default size for ``embed_dim=384`` is ~0.89M parameters.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        *,
        agent_hidden_dim: int = 1024,
        gate_hidden_dim: int = 128,
        dropout: float = 0.0,
        out_norm: bool = False,
    ) -> None:
        super().__init__()
        embed_dim = int(embed_dim)
        agent_hidden_dim = int(agent_hidden_dim)
        gate_hidden_dim = int(gate_hidden_dim)
        if embed_dim <= 0 or agent_hidden_dim <= 0 or gate_hidden_dim <= 0:
            raise ValueError("embed_dim, agent_hidden_dim and gate_hidden_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.embed_dim = embed_dim
        self.agent_hidden_dim = agent_hidden_dim
        self.gate_hidden_dim = gate_hidden_dim
        self.dropout = float(dropout)
        self.out_norm = nn.LayerNorm(embed_dim) if out_norm else None

        self.wrist_norm = nn.LayerNorm(embed_dim)
        self.agent_norm = nn.LayerNorm(embed_dim)
        self.agent_in = nn.Linear(embed_dim, agent_hidden_dim)
        self.agent_act = nn.GELU()
        self.agent_dropout = nn.Dropout(self.dropout)
        self.agent_out = nn.Linear(agent_hidden_dim, embed_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * embed_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(gate_hidden_dim, 1),
        )
        # Zero-initialized residual output: fused == wrist at init.
        nn.init.zeros_(self.agent_out.weight)
        nn.init.zeros_(self.agent_out.bias)

    def config_dict(self) -> dict[str, Any]:
        return {
            "embed_dim": self.embed_dim,
            "agent_hidden_dim": self.agent_hidden_dim,
            "gate_hidden_dim": self.gate_hidden_dim,
            "dropout": self.dropout,
            "out_norm": self.out_norm is not None,
        }

    def forward(self, wrist_features: torch.Tensor, agent_features: torch.Tensor) -> torch.Tensor:
        if wrist_features.ndim != 2 or agent_features.ndim != 2:
            raise ValueError(
                "CrossViewFusion expects [B, embed_dim] features, got "
                f"{tuple(wrist_features.shape)} and {tuple(agent_features.shape)}"
            )
        if wrist_features.shape != agent_features.shape:
            raise ValueError(
                "wrist_features and agent_features must share shape, got "
                f"{tuple(wrist_features.shape)} and {tuple(agent_features.shape)}"
            )
        if wrist_features.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected embed_dim={self.embed_dim}, got {wrist_features.shape[1]}"
            )
        wrist_norm = self.wrist_norm(wrist_features)
        agent_norm = self.agent_norm(agent_features)
        agent_delta = self.agent_out(
            self.agent_dropout(self.agent_act(self.agent_in(agent_norm)))
        )
        gate = torch.sigmoid(
            self.gate_mlp(torch.cat([wrist_norm, agent_norm], dim=-1))
        )
        fused = wrist_features + gate * agent_delta
        if self.out_norm is not None:
            fused = self.out_norm(fused)
        return fused


class TemporalFusion(nn.Module):
    """Gated residual fusion over a short history of visual features.

    ``history_features`` is ordered oldest -> newest; the current feature is
    ``history[:, -1]``. Older frames are normalized and summarized by a GRU,
    then a zero-initialized projection produces a gated residual on the current
    feature: ``fused = current + gate * delta(context)``. At initialization
    ``fused == current`` exactly, and a single-frame history is always returned
    unchanged (or LayerNorm'd when ``out_norm=True``).

    Default size for ``embed_dim=384, hidden_dim=256`` is ~0.68M parameters.
    """

    def __init__(
        self,
        embed_dim: int = 384,
        *,
        hidden_dim: int = 256,
        gate_hidden_dim: int = 128,
        dropout: float = 0.0,
        out_norm: bool = False,
    ) -> None:
        super().__init__()
        embed_dim = int(embed_dim)
        hidden_dim = int(hidden_dim)
        gate_hidden_dim = int(gate_hidden_dim)
        if embed_dim <= 0 or hidden_dim <= 0 or gate_hidden_dim <= 0:
            raise ValueError("embed_dim, hidden_dim and gate_hidden_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.gate_hidden_dim = gate_hidden_dim
        self.dropout = float(dropout)
        self.out_norm = nn.LayerNorm(embed_dim) if out_norm else None

        self.previous_norm = nn.LayerNorm(embed_dim)
        self.current_norm = nn.LayerNorm(embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, num_layers=1, batch_first=True)
        self.context_dropout = nn.Dropout(self.dropout)
        self.context_proj = nn.Linear(hidden_dim, embed_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim + hidden_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(gate_hidden_dim, 1),
        )
        # Zero-initialized residual output: fused == current at init.
        nn.init.zeros_(self.context_proj.weight)
        nn.init.zeros_(self.context_proj.bias)

    def config_dict(self) -> dict[str, Any]:
        return {
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "gate_hidden_dim": self.gate_hidden_dim,
            "dropout": self.dropout,
            "out_norm": self.out_norm is not None,
        }

    def forward(self, history_features: torch.Tensor) -> torch.Tensor:
        if history_features.ndim != 3:
            raise ValueError(
                "TemporalFusion expects [B, T, embed_dim] history features, got "
                f"{tuple(history_features.shape)}"
            )
        if history_features.shape[2] != self.embed_dim:
            raise ValueError(
                f"Expected embed_dim={self.embed_dim}, got {history_features.shape[2]}"
            )
        if history_features.shape[1] < 1:
            raise ValueError("history_features must contain at least one frame")
        current = history_features[:, -1]
        if history_features.shape[1] == 1:
            return self.out_norm(current) if self.out_norm is not None else current
        previous = self.previous_norm(history_features[:, :-1])
        context, _ = self.gru(previous)
        context = context[:, -1]
        delta = self.context_proj(self.context_dropout(context))
        gate = torch.sigmoid(
            self.gate_mlp(torch.cat([self.current_norm(current), context], dim=-1))
        )
        fused = current + gate * delta
        if self.out_norm is not None:
            fused = self.out_norm(fused)
        return fused


_FUSION_TYPES.update(
    {"CrossViewFusion": CrossViewFusion, "TemporalFusion": TemporalFusion}
)


def build_fusion_module(config: Mapping[str, Any]) -> nn.Module:
    """Instantiate a fusion module from a saved ``config_dict`` (with ``type``)."""
    if config is None:
        raise ValueError("fusion config must not be None")
    options = dict(config)
    kind = options.pop("type", None) or options.pop("kind", None)
    if kind is None:
        if "agent_hidden_dim" in options:
            kind = "CrossViewFusion"
        elif "hidden_dim" in options:
            kind = "TemporalFusion"
    if kind not in _FUSION_TYPES:
        raise ValueError(
            f"Unknown fusion module type {kind!r}; choose from {list(_FUSION_TYPES)}"
        )
    return _FUSION_TYPES[kind](**options)


def _fusion_config_for(module: nn.Module, kind: str) -> dict[str, Any]:
    config_method = getattr(module, "config_dict", None)
    if not callable(config_method):
        raise TypeError(
            f"{kind} module {type(module).__name__} must define config_dict() "
            "to be checkpointed"
        )
    options = dict(config_method())
    options.pop("type", None)
    return {"type": kind, **options}


def _build_fusion_with_dim(fusion_cls, embed_dim: int, kwargs: Any) -> nn.Module:
    options = dict(kwargs or {})
    options.pop("type", None)
    options.pop("kind", None)
    options["embed_dim"] = int(embed_dim)
    try:
        return fusion_cls(**options)
    except TypeError as error:
        raise TypeError(
            f"Invalid {fusion_cls.__name__} options {sorted(options)}: {error}"
        ) from error


def make_agentview_encoder(base_model: nn.Module) -> nn.Module:
    """Create a fresh vision encoder initialized from ``base_model.online_encoder``.

    The architecture comes from the base config (with pretrained weights
    disabled) and the trained wrist-encoder weights are copied, so the
    agentview branch starts from the wrist visual representations. The new
    encoder is placed on the same device/dtype as the base encoder.
    """
    online_encoder = base_model.online_encoder
    config = getattr(base_model, "config", None)
    encoder = None
    if config is not None:
        try:
            container = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
            container["model"]["vision_encoder"]["pretrained"] = False
            encoder = create_vision_encoder(OmegaConf.create(container))
        except Exception:
            encoder = None
    if encoder is None:
        encoder = copy.deepcopy(online_encoder)
    encoder.load_state_dict(online_encoder.state_dict(), strict=True)
    return _align_module(encoder, base_model)


class _ArchPolicy(nn.Module):
    """Shared policy plumbing for the multi-view/history wrappers."""

    mode: str = ""
    _NEW_MODULE_NAMES: tuple[str, ...] = ()

    def __init__(
        self,
        base_model: nn.Module,
        condition_encoder: Any,
        *,
        camera_names: Sequence[str],
        history_len: int,
        expected_cameras: int,
    ) -> None:
        super().__init__()
        if not isinstance(base_model, nn.Module):
            raise TypeError("base_model must be an nn.Module")
        if not hasattr(condition_encoder, "forward_conditions"):
            raise TypeError(
                "condition_encoder must expose forward_conditions(conditions, device=...)"
            )
        if not hasattr(base_model, "embed_dim") or not hasattr(base_model, "online_encoder"):
            raise TypeError("base_model must be a Roll-JEPA CNNBPTTPolicy-like module")
        base_latent_dim = getattr(base_model, "latent_dim", None)
        if base_latent_dim is not None and int(base_latent_dim) != int(base_model.embed_dim):
            raise ValueError(
                "Multi-view/temporal policies require a wrist-only base model "
                f"(latent_dim == embed_dim); got latent_dim={base_latent_dim}, "
                f"embed_dim={base_model.embed_dim}. Pass camera_names to the wrapper "
                "instead of widening the base config."
            )
        camera_names = tuple(str(name) for name in camera_names)
        wrist_index, agent_index = _resolve_camera_indices(camera_names, expected_cameras)
        history_len = int(history_len)
        if history_len <= 0:
            raise ValueError("history_len must be a positive integer")
        encoder_dim = getattr(condition_encoder, "embed_dim", None)
        if encoder_dim is not None and int(encoder_dim) != int(base_model.embed_dim):
            raise ValueError(
                f"Condition encoder outputs {encoder_dim}-d vectors but Roll-JEPA "
                f"expects {base_model.embed_dim}-d task embeddings"
            )
        self.base_model = base_model
        self.condition_encoder = condition_encoder
        self.camera_names = camera_names
        self.history_len = history_len
        self.num_cameras = len(camera_names)
        self._wrist_index = wrist_index
        self._agent_index = agent_index

    @property
    def embed_dim(self) -> int:
        return int(self.base_model.embed_dim)

    @property
    def device(self) -> torch.device:
        return _reference_device_dtype(self.base_model)[0]

    @property
    def new_module_names(self) -> tuple[str, ...]:
        """Names of the wrapper's trainable new modules (relative to ``state_dict``)."""
        return self._NEW_MODULE_NAMES

    def _prepare_pixel_values(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError("pixel_values must be a torch.Tensor")
        if pixel_values.ndim == 5:
            pixel_values = pixel_values.unsqueeze(1)
        elif pixel_values.ndim != 6:
            raise ValueError(
                "Expected pixel_values of shape [B, T, C, 3, H, W] or [B, C, 3, H, W], "
                f"got {tuple(pixel_values.shape)}"
            )
        batch, history, cameras, channels = pixel_values.shape[:4]
        if channels != 3:
            raise ValueError(f"Expected 3 RGB channels, got {channels}")
        if cameras != self.num_cameras:
            raise ValueError(
                f"Expected {self.num_cameras} camera view(s) for {self.camera_names}, "
                f"got {cameras}"
            )
        if not 1 <= history <= self.history_len:
            raise ValueError(
                f"Expected 1..{self.history_len} history frame(s) for "
                f"history_len={self.history_len}, got {history}"
            )
        if pixel_values.dtype != torch.uint8 and not pixel_values.is_floating_point():
            raise TypeError(
                "pixel_values must be uint8 raw pixels or already-normalized "
                "floating point tensors"
            )
        return pixel_values

    def _validate_conditions(self, conditions: Sequence[StructuredCondition], batch: int) -> None:
        try:
            count = len(conditions)
        except TypeError as error:
            raise TypeError("conditions must be a sequence of StructuredCondition") from error
        if count != batch:
            raise ValueError(
                f"Expected {batch} condition(s) for batch size {batch}, got {count}"
            )

    def encode_conditions(
        self, conditions: Sequence[StructuredCondition], device: str | torch.device | None = None
    ) -> torch.Tensor:
        """Encode structured conditions with the (normally frozen) condition encoder."""
        target_device = torch.device(device) if device is not None else self.device
        function = self.condition_encoder.forward_conditions
        try:
            parameters = inspect.signature(function).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "device" in parameters:
            return function(conditions, device=target_device)
        return function(conditions)

    def predict_action(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
    ) -> torch.Tensor:
        """Return normalized action chunks ``[B, action_chunk_size, action_dim]``."""
        views = self.encode_views(pixel_values)
        features = views["features"]
        self._validate_conditions(conditions, features.shape[0])
        task_embedding = self.encode_conditions(conditions, device=features.device)
        return self.base_model.predict_action(
            features, state, task_embedding=task_embedding
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
    ) -> torch.Tensor:
        return self.predict_action(pixel_values, state, conditions)

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.base_model.denormalize_action(action)

    def forward_for_training(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
        *,
        future_pixel_values: torch.Tensor | None = None,
        future_state: torch.Tensor | None = None,
        action_sequence: torch.Tensor | None = None,
        future_conditions: Sequence[StructuredCondition] | None = None,
    ) -> dict[str, Any]:
        """Run the pieces used by the action-supervised training objective.

        ``action_sequence`` (optional) is the normalized action chunk
        ``[B, action_chunk_size, action_dim]``, as consumed by
        ``training.fusion_jepa_loss``; when given, the base future-feature
        predictor is evaluated on the current fused features. ``future_pixel_values``
        enables the next-action prediction used by the next-action loss.

        Returns a dict with ``features``, ``views``, ``task_embedding`` and
        ``action`` plus, when requested, ``future_features``, ``next_action``,
        ``future_features_prediction`` and the corresponding view dicts.
        """
        views = self.encode_views(pixel_values)
        features = views["features"]
        self._validate_conditions(conditions, features.shape[0])
        task_embedding = self.encode_conditions(conditions, device=features.device)
        output: dict[str, Any] = {
            "features": features,
            "views": views,
            "task_embedding": task_embedding,
            "action": self.base_model.predict_action(
                features, state, task_embedding=task_embedding
            ),
        }
        if action_sequence is not None:
            output["future_features_prediction"] = self.base_model.predict_future_feature(
                features, action_sequence
            )
        if future_pixel_values is not None:
            future_views = self.encode_views(future_pixel_values)
            future_features = future_views["features"]
            if future_conditions is not None:
                self._validate_conditions(future_conditions, future_features.shape[0])
                future_task_embedding = self.encode_conditions(
                    future_conditions, device=future_features.device
                )
            else:
                future_task_embedding = task_embedding
            output["future_views"] = future_views
            output["future_features"] = future_features
            output["next_action"] = self.base_model.predict_action(
                future_features, future_state, task_embedding=future_task_embedding
            )
        return output


class MultiViewPolicy(_ArchPolicy):
    """Wrist + agentview policy for the current frame (``history_len=1``).

    Pixel layout is ``[B, T, 2, 3, H, W]`` where camera 0 is the wrist view and
    camera 1 is agentview for the default camera names.
    """

    mode = "multiview"
    _NEW_MODULE_NAMES = ("agentview_encoder", "fusion")

    def __init__(
        self,
        base_model: nn.Module,
        condition_encoder: Any,
        agentview_encoder: nn.Module | None = None,
        fusion: nn.Module | None = None,
        camera_names: Sequence[str] = ("robot0_eye_in_hand", "agentview"),
        history_len: int = 1,
    ) -> None:
        super().__init__(
            base_model,
            condition_encoder,
            camera_names=camera_names,
            history_len=history_len,
            expected_cameras=2,
        )
        if agentview_encoder is None:
            agentview_encoder = make_agentview_encoder(base_model)
        if not isinstance(agentview_encoder, nn.Module):
            raise TypeError("agentview_encoder must be an nn.Module")
        feature_dim = getattr(agentview_encoder, "feature_dim", None)
        if feature_dim is not None and int(feature_dim) != self.embed_dim:
            raise ValueError(
                f"agentview_encoder outputs {feature_dim}-d features but the base "
                f"policy expects {self.embed_dim}-d features"
            )
        agentview_encoder = _align_module(agentview_encoder, base_model)
        if fusion is None:
            fusion = _align_module(CrossViewFusion(self.embed_dim), base_model)
        if not isinstance(fusion, nn.Module):
            raise TypeError("fusion must be an nn.Module")
        fusion_dim = getattr(fusion, "embed_dim", self.embed_dim)
        if int(fusion_dim) != self.embed_dim:
            raise ValueError(
                f"fusion expects embed_dim={fusion_dim} but base model uses {self.embed_dim}"
            )
        self.agentview_encoder = agentview_encoder
        self.fusion = fusion

    def encode_views(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode wrist and agentview views; return fused/wrist/agent features."""
        pixels = self._prepare_pixel_values(pixel_values)
        normalized = self.base_model.normalize_pixel_values(pixels)
        current = normalized[:, -1]
        wrist_pixels = current[:, self._wrist_index]
        agent_pixels = current[:, self._agent_index]
        wrist_features = self.base_model.online_encoder(wrist_pixels)
        agent_features = self.agentview_encoder(agent_pixels)
        fused = self.fusion(wrist_features, agent_features)
        return {
            "features": fused,
            "wrist": wrist_features,
            "agent": agent_features,
        }


class TemporalPolicy(_ArchPolicy):
    """Wrist history policy (``history_len`` frames, oldest -> newest).

    Pixel layout is ``[B, T, 1, 3, H, W]``; the current frame is the last one.
    """

    mode = "temporal"
    _NEW_MODULE_NAMES = ("temporal_fusion",)

    def __init__(
        self,
        base_model: nn.Module,
        condition_encoder: Any,
        temporal_fusion: nn.Module | None = None,
        camera_names: Sequence[str] = ("robot0_eye_in_hand",),
        history_len: int = 3,
    ) -> None:
        super().__init__(
            base_model,
            condition_encoder,
            camera_names=camera_names,
            history_len=history_len,
            expected_cameras=1,
        )
        if temporal_fusion is None:
            temporal_fusion = _align_module(TemporalFusion(self.embed_dim), base_model)
        if not isinstance(temporal_fusion, nn.Module):
            raise TypeError("temporal_fusion must be an nn.Module")
        fusion_dim = getattr(temporal_fusion, "embed_dim", self.embed_dim)
        if int(fusion_dim) != self.embed_dim:
            raise ValueError(
                f"temporal_fusion expects embed_dim={fusion_dim} but base model uses "
                f"{self.embed_dim}"
            )
        self.temporal_fusion = temporal_fusion

    def encode_views(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode the wrist history; return fused feature and per-frame history."""
        pixels = self._prepare_pixel_values(pixel_values)
        normalized = self.base_model.normalize_pixel_values(pixels)
        batch, history_len = normalized.shape[:2]
        frames = normalized[:, :, self._wrist_index].flatten(0, 1)
        history = self.base_model.online_encoder(frames).reshape(
            batch, history_len, self.embed_dim
        )
        fused = self.temporal_fusion(history)
        return {"features": fused, "history": history}


class MultiViewTemporalPolicy(_ArchPolicy):
    """Combined wrist history + current agentview policy.

    The wrist history is encoded per frame and fused temporally into
    ``wrist_fused``; the current agentview frame is fused into it with
    :class:`CrossViewFusion`. Pixel layout is ``[B, T, 2, 3, H, W]``.
    """

    mode = "multi_temporal"
    _NEW_MODULE_NAMES = ("agentview_encoder", "fusion", "temporal_fusion")

    def __init__(
        self,
        base_model: nn.Module,
        condition_encoder: Any,
        agentview_encoder: nn.Module | None = None,
        fusion: nn.Module | None = None,
        temporal_fusion: nn.Module | None = None,
        camera_names: Sequence[str] = ("robot0_eye_in_hand", "agentview"),
        history_len: int = 3,
    ) -> None:
        super().__init__(
            base_model,
            condition_encoder,
            camera_names=camera_names,
            history_len=history_len,
            expected_cameras=2,
        )
        if agentview_encoder is None:
            agentview_encoder = make_agentview_encoder(base_model)
        if not isinstance(agentview_encoder, nn.Module):
            raise TypeError("agentview_encoder must be an nn.Module")
        feature_dim = getattr(agentview_encoder, "feature_dim", None)
        if feature_dim is not None and int(feature_dim) != self.embed_dim:
            raise ValueError(
                f"agentview_encoder outputs {feature_dim}-d features but the base "
                f"policy expects {self.embed_dim}-d features"
            )
        agentview_encoder = _align_module(agentview_encoder, base_model)
        if fusion is None:
            fusion = _align_module(CrossViewFusion(self.embed_dim), base_model)
        if not isinstance(fusion, nn.Module):
            raise TypeError("fusion must be an nn.Module")
        if int(getattr(fusion, "embed_dim", self.embed_dim)) != self.embed_dim:
            raise ValueError(
                f"fusion expects embed_dim={getattr(fusion, 'embed_dim', None)} but "
                f"base model uses {self.embed_dim}"
            )
        if temporal_fusion is None:
            temporal_fusion = _align_module(TemporalFusion(self.embed_dim), base_model)
        if not isinstance(temporal_fusion, nn.Module):
            raise TypeError("temporal_fusion must be an nn.Module")
        if int(getattr(temporal_fusion, "embed_dim", self.embed_dim)) != self.embed_dim:
            raise ValueError(
                f"temporal_fusion expects embed_dim="
                f"{getattr(temporal_fusion, 'embed_dim', None)} but base model uses "
                f"{self.embed_dim}"
            )
        self.agentview_encoder = agentview_encoder
        self.fusion = fusion
        self.temporal_fusion = temporal_fusion

    def encode_views(self, pixel_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return combined feature, temporally fused wrist, agent and wrist history."""
        pixels = self._prepare_pixel_values(pixel_values)
        normalized = self.base_model.normalize_pixel_values(pixels)
        batch, history_len = normalized.shape[:2]
        wrist_frames = normalized[:, :, self._wrist_index].flatten(0, 1)
        wrist_history = self.base_model.online_encoder(wrist_frames).reshape(
            batch, history_len, self.embed_dim
        )
        wrist_fused = self.temporal_fusion(wrist_history)
        agent_pixels = normalized[:, -1, self._agent_index]
        agent_features = self.agentview_encoder(agent_pixels)
        fused = self.fusion(wrist_fused, agent_features)
        return {
            "features": fused,
            "wrist": wrist_fused,
            "agent": agent_features,
            "history": wrist_history,
        }


def build_policy_from_base(
    config: Any,
    base_model: nn.Module,
    condition_encoder: Any,
    mode: str,
    *,
    camera_names: Sequence[str] | None = None,
    history_len: int | None = None,
    agentview_encoder: nn.Module | None = None,
    fusion: nn.Module | None = None,
    temporal_fusion: nn.Module | None = None,
    fusion_kwargs: Mapping[str, Any] | None = None,
    temporal_fusion_kwargs: Mapping[str, Any] | None = None,
) -> _ArchPolicy:
    """Build a P1-A wrapper around a (normally frozen) wrist-only base policy.

    New modules are created with defaults if not supplied and placed on the same
    device/dtype as ``base_model``. ``config`` is optional; if it has an ``arch``
    section the following keys are used as defaults (explicit arguments win)::

        arch:
          camera_names: [...]              # shared, used when its length matches
          history_len: 3
          multiview: {camera_names: [...], history_len: 1, fusion: {...}}
          temporal: {camera_names: [...], history_len: 3, temporal_fusion: {...}}
          multi_temporal: {camera_names: [...], history_len: 3, fusion: {...},
                           temporal_fusion: {...}}
          fusion: {agent_hidden_dim: 1024, gate_hidden_dim: 128, dropout: 0.0}
          temporal_fusion: {hidden_dim: 256, gate_hidden_dim: 128, dropout: 0.0}

    ``requires_grad`` flags are left untouched: freeze ``base_model`` and
    ``condition_encoder`` in the training script and optimize
    ``policy.new_module_names`` (plus the agentview adapter if desired).
    """
    mode = _validate_mode(mode)
    expected_cameras = _expected_cameras(mode)
    arch = _optional_get(config, "arch", None)
    mode_arch = _optional_get(arch, mode, None)

    if camera_names is None:
        camera_names = _optional_get(mode_arch, "camera_names", None)
        if camera_names is None:
            shared = _optional_get(arch, "camera_names", None)
            if shared is not None and len(shared) == expected_cameras:
                camera_names = shared
        if camera_names is None:
            camera_names = _DEFAULT_CAMERAS[mode]
    if history_len is None:
        history_len = _optional_get(mode_arch, "history_len", None)
        if history_len is None:
            history_len = _optional_get(arch, "history_len", None)
        if history_len is None:
            history_len = _DEFAULT_HISTORY_LEN[mode]
    history_len = int(history_len)

    if mode == "temporal" and (agentview_encoder is not None or fusion is not None):
        raise ValueError("temporal mode does not use agentview_encoder or fusion")
    if mode == "multiview" and temporal_fusion is not None:
        raise ValueError("multiview mode does not use temporal_fusion")

    embed_dim = int(base_model.embed_dim)
    if _has_agent_view(mode):
        if agentview_encoder is None:
            agentview_encoder = make_agentview_encoder(base_model)
        feature_dim = getattr(agentview_encoder, "feature_dim", None)
        if feature_dim is not None and int(feature_dim) != embed_dim:
            raise ValueError(
                f"agentview_encoder outputs {feature_dim}-d features but the base "
                f"policy expects {embed_dim}-d features"
            )
    if mode in ("multiview", "multi_temporal"):
        if fusion is None:
            kwargs = fusion_kwargs
            if kwargs is None:
                kwargs = _optional_get(mode_arch, "fusion", None)
            if kwargs is None:
                kwargs = _optional_get(arch, "fusion", None)
            fusion = _build_fusion_with_dim(CrossViewFusion, embed_dim, kwargs)
            fusion = _align_module(fusion, base_model)
        elif int(getattr(fusion, "embed_dim", embed_dim)) != embed_dim:
            raise ValueError(
                f"fusion expects embed_dim={getattr(fusion, 'embed_dim', None)} but "
                f"base model uses {embed_dim}"
            )
    if _has_temporal_fusion(mode):
        if temporal_fusion is None:
            kwargs = temporal_fusion_kwargs
            if kwargs is None:
                kwargs = _optional_get(mode_arch, "temporal_fusion", None)
            if kwargs is None:
                kwargs = _optional_get(arch, "temporal_fusion", None)
            temporal_fusion = _build_fusion_with_dim(TemporalFusion, embed_dim, kwargs)
            temporal_fusion = _align_module(temporal_fusion, base_model)
        elif int(getattr(temporal_fusion, "embed_dim", embed_dim)) != embed_dim:
            raise ValueError(
                f"temporal_fusion expects embed_dim="
                f"{getattr(temporal_fusion, 'embed_dim', None)} but base model uses "
                f"{embed_dim}"
            )

    if mode == "multiview":
        return MultiViewPolicy(
            base_model,
            condition_encoder,
            agentview_encoder=agentview_encoder,
            fusion=fusion,
            camera_names=camera_names,
            history_len=history_len,
        )
    if mode == "temporal":
        return TemporalPolicy(
            base_model,
            condition_encoder,
            temporal_fusion=temporal_fusion,
            camera_names=camera_names,
            history_len=history_len,
        )
    return MultiViewTemporalPolicy(
        base_model,
        condition_encoder,
        agentview_encoder=agentview_encoder,
        fusion=fusion,
        temporal_fusion=temporal_fusion,
        camera_names=camera_names,
        history_len=history_len,
    )


def _policy_mode(policy: nn.Module) -> str:
    mode = getattr(policy, "mode", None)
    if mode in MULTIVIEW_MODES:
        return mode
    if hasattr(policy, "temporal_fusion") and hasattr(policy, "agentview_encoder"):
        return "multi_temporal"
    if hasattr(policy, "temporal_fusion"):
        return "temporal"
    if hasattr(policy, "agentview_encoder") or hasattr(policy, "fusion"):
        return "multiview"
    raise TypeError(
        f"Cannot determine P1-A mode for policy of type {type(policy).__name__}"
    )


def _serialize_labels(
    base_labels: Mapping[str, Any], task_names: Sequence[str]
) -> dict[str, dict[str, Any]]:
    if not isinstance(base_labels, Mapping):
        raise TypeError("base_labels must be a mapping from task name to StructuredCondition")
    missing = [name for name in task_names if name not in base_labels]
    if missing:
        raise KeyError(f"Missing condition labels for tasks: {missing[:5]}")
    labels: dict[str, dict[str, Any]] = {}
    for name in task_names:
        entry = base_labels[name]
        if isinstance(entry, StructuredCondition):
            labels[name] = entry.to_dict()
        elif isinstance(entry, Mapping):
            labels[name] = StructuredCondition.from_dict(dict(entry)).to_dict()
        else:
            raise TypeError(
                f"Unsupported label for task {name!r}: {type(entry).__name__}"
            )
    return labels


def save_multiview_checkpoint(
    path: str | Path,
    policy: nn.Module,
    config: Any,
    base_task_names: Sequence[str],
    base_labels: Mapping[str, Any],
    mode: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save the frozen base policy, condition encoder and P1-A fusion modules.

    ``mode`` must be one of ``multiview``, ``temporal`` or ``multi_temporal``;
    when omitted it is inferred from ``policy``.  ``base_task_names`` must match
    ``policy.base_model.task_names`` and ``base_labels`` must contain a
    ``StructuredCondition`` for every base task.  The destination path is
    returned.
    """
    destination = Path(path)
    policy_mode = _policy_mode(policy)
    if mode is None:
        mode = policy_mode
    mode = _validate_mode(mode)
    if mode != policy_mode:
        raise ValueError(
            f"mode {mode!r} does not match policy mode {policy_mode!r} "
            f"({type(policy).__name__})"
        )
    names = [str(name) for name in base_task_names]
    if not names:
        raise ValueError("base_task_names must not be empty")
    model_names = getattr(policy.base_model, "task_names", None)
    if model_names is not None:
        model_names = [str(name) for name in model_names]
        if model_names != names:
            raise ValueError(
                "base_task_names must match policy.base_model.task_names order; "
                f"got {len(names)} names vs {len(model_names)} model tasks"
            )
    if config is None:
        config = getattr(policy.base_model, "config", None)
    if config is None:
        raise ValueError("config is required to save base_config")
    labels = _serialize_labels(base_labels, names)

    base_model = getattr(policy, "base_model", None)
    encoder = getattr(policy, "condition_encoder", None)
    if base_model is None or encoder is None:
        raise TypeError("policy must expose base_model and condition_encoder")
    encoder_config_method = getattr(encoder, "config_dict", None)
    if not callable(encoder_config_method) or not hasattr(encoder, "state_dict"):
        raise TypeError(
            "condition_encoder must define config_dict() and state_dict() to be checkpointed"
        )

    container = OmegaConf.to_container(OmegaConf.create(config), resolve=True)
    model_config = container.setdefault("model", {})
    vision_config = model_config.setdefault("vision_encoder", {})
    vision_config["pretrained"] = False

    camera_names = tuple(
        getattr(policy, "camera_names", _DEFAULT_CAMERAS[mode])
    )
    history_len = int(getattr(policy, "history_len", _DEFAULT_HISTORY_LEN[mode]))
    payload: dict[str, Any] = {
        "format": MULTIVIEW_CHECKPOINT_FORMAT,
        "version": MULTIVIEW_VERSION,
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "base_config": container,
        "base_task_names": names,
        "task_names": names,
        "base_model_state_dict": _cpu_state_dict(base_model),
        "encoder_config": dict(encoder_config_method()),
        "encoder_state_dict": _cpu_state_dict(encoder),
        "camera_names": list(camera_names),
        "history_len": history_len,
        "labels": labels,
        "metadata": dict(metadata or {}),
    }

    agentview_state = None
    fusion_config = None
    fusion_state = None
    temporal_config = None
    temporal_state = None
    if mode == "multiview":
        agentview_state = _cpu_state_dict(policy.agentview_encoder)
        fusion_config = _fusion_config_for(policy.fusion, "CrossViewFusion")
        fusion_state = _cpu_state_dict(policy.fusion)
    elif mode == "temporal":
        fusion_config = _fusion_config_for(policy.temporal_fusion, "TemporalFusion")
        fusion_state = _cpu_state_dict(policy.temporal_fusion)
    else:
        agentview_state = _cpu_state_dict(policy.agentview_encoder)
        fusion_config = _fusion_config_for(policy.fusion, "CrossViewFusion")
        fusion_state = _cpu_state_dict(policy.fusion)
        temporal_config = _fusion_config_for(policy.temporal_fusion, "TemporalFusion")
        temporal_state = _cpu_state_dict(policy.temporal_fusion)

    if agentview_state is not None:
        payload["agentview_encoder_state_dict"] = agentview_state
    payload["fusion_config"] = fusion_config
    payload["fusion_state_dict"] = fusion_state
    if temporal_config is not None:
        payload["temporal_fusion_config"] = temporal_config
        payload["temporal_fusion_state_dict"] = temporal_state

    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination


def load_multiview_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    norm_stats_path: str | Path | None = None,
) -> tuple[Any, _ArchPolicy, dict[str, StructuredCondition], dict[str, Any]]:
    """Load a P1-A checkpoint written by :func:`save_multiview_checkpoint`.

    Returns ``(config, policy, labels, metadata)`` with the policy in eval mode,
    float32, on ``device``.  A relative ``dataset.norm_stats_path`` is resolved
    against the repository root when that candidate exists; ``norm_stats_path``
    overrides the stored path.
    """
    if device is None:
        device = "cpu"
    target_device = torch.device(device)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != MULTIVIEW_CHECKPOINT_FORMAT:
        raise ValueError("Not a Roll-JEPA multi-view checkpoint")
    if payload.get("version") != MULTIVIEW_VERSION:
        raise ValueError(
            f"Unsupported multi-view checkpoint version: {payload.get('version')}"
        )
    if "schema_version" in payload and payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint schema {payload.get('schema_version')!r} does not match "
            f"{SCHEMA_VERSION!r}"
        )
    mode = _validate_mode(payload.get("mode"))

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
    base_model = create_jepa_model(config, base_task_names, config.dataset.norm_stats_path)
    _load_state_strict(base_model, payload["base_model_state_dict"], "Base model")

    encoder_config = payload.get("encoder_config", payload.get("interface_config"))
    encoder_state = payload.get("encoder_state_dict", payload.get("interface_state_dict"))
    if encoder_config is None or encoder_state is None:
        raise ValueError("Checkpoint is missing condition encoder config/state")
    encoder = create_condition_encoder(dict(encoder_config))
    _load_state_strict(encoder, encoder_state, "Condition encoder")

    agentview_encoder = None
    if _has_agent_view(mode):
        agentview_state = payload.get("agentview_encoder_state_dict")
        if agentview_state is None:
            raise ValueError(
                f"Checkpoint mode {mode!r} is missing agentview_encoder_state_dict"
            )
        agentview_encoder = create_vision_encoder(config)
        _load_state_strict(agentview_encoder, agentview_state, "Agentview encoder")

    fusion = None
    temporal_fusion = None
    if _has_temporal_fusion(mode):
        if mode == "temporal":
            temporal_config = payload.get("temporal_fusion_config") or payload.get(
                "fusion_config"
            )
            temporal_state = payload.get("temporal_fusion_state_dict") or payload.get(
                "fusion_state_dict"
            )
        else:
            temporal_config = payload.get("temporal_fusion_config")
            temporal_state = payload.get("temporal_fusion_state_dict")
        if temporal_config is None or temporal_state is None:
            raise ValueError(
                f"Checkpoint mode {mode!r} is missing temporal fusion config/state"
            )
        temporal_fusion = build_fusion_module(temporal_config)
        if not isinstance(temporal_fusion, TemporalFusion):
            raise ValueError("temporal fusion config does not describe a TemporalFusion")
        _load_state_strict(temporal_fusion, temporal_state, "Temporal fusion")

    if mode in ("multiview", "multi_temporal"):
        fusion_config = payload.get("fusion_config")
        fusion_state = payload.get("fusion_state_dict")
        if fusion_config is None or fusion_state is None:
            raise ValueError(
                f"Checkpoint mode {mode!r} is missing cross-view fusion config/state"
            )
        fusion = build_fusion_module(fusion_config)
        if not isinstance(fusion, CrossViewFusion):
            raise ValueError("fusion config does not describe a CrossViewFusion")
        _load_state_strict(fusion, fusion_state, "Cross-view fusion")

    camera_names = tuple(payload.get("camera_names") or _DEFAULT_CAMERAS[mode])
    history_len = int(payload.get("history_len", _DEFAULT_HISTORY_LEN[mode]))
    policy = build_policy_from_base(
        config,
        base_model,
        encoder,
        mode,
        camera_names=camera_names,
        history_len=history_len,
        agentview_encoder=agentview_encoder,
        fusion=fusion,
        temporal_fusion=temporal_fusion,
    )
    policy.to(device=target_device, dtype=torch.float32).eval()

    labels_payload = payload.get("labels")
    if not isinstance(labels_payload, Mapping):
        raise ValueError("Checkpoint is missing condition labels")
    labels = {
        str(name): StructuredCondition.from_dict(entry)
        for name, entry in labels_payload.items()
    }
    missing = [name for name in base_task_names if name not in labels]
    if missing:
        raise ValueError(f"Checkpoint labels are missing tasks: {missing[:5]}")
    metadata = dict(payload.get("metadata") or {})
    return config, policy, labels, metadata


__all__ = [
    "CrossViewFusion",
    "TemporalFusion",
    "MultiViewPolicy",
    "TemporalPolicy",
    "MultiViewTemporalPolicy",
    "MULTIVIEW_CHECKPOINT_FORMAT",
    "MULTIVIEW_VERSION",
    "MULTIVIEW_MODES",
    "PROJECT_ROOT",
    "build_fusion_module",
    "build_policy_from_base",
    "load_multiview_checkpoint",
    "make_agentview_encoder",
    "save_multiview_checkpoint",
]
