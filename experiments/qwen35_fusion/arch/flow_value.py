"""Flow-matching action generation with V/Q value selection (P1-B).

Lightweight pi1-style architecture for the complex-task generalization study:

* :class:`FlowActionHead` models the conditional rectified-flow velocity field
  over normalized action chunks and generates chunks by Euler integration.
* :class:`ValueExpert` provides a state/context value head (V) and an
  action-conditioned Q head (Q) over the same policy context.
* :class:`FlowVQPolicy` wraps the Roll-JEPA base policy, builds the exact
  action-head context (visual features + projected task embedding + proprio),
  samples K action candidates and selects one by Q value (or takes the first).

The base policy, condition encoder, flow head and optional value expert are all
saved in one self-contained checkpoint (``roll_jepa_flowvq`` v1). Training and
inference should call :meth:`FlowActionHead.sample` / :meth:`FlowVQPolicy.predict_action`
under ``torch.no_grad()`` or ``torch.inference_mode()`` when gradients are not
needed.

Note on normalization: actions handled by :class:`FlowActionHead` and
:class:`ValueExpert` are *normalized* actions in roughly ``[-1, 1]``. Calling
``FlowVQPolicy.predict_action`` returns normalized chunks; use
``FlowVQPolicy.denormalize_action`` to map back to environment units.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch import nn

from ..interface import create_condition_encoder
from ..schema import SCHEMA_VERSION, StructuredCondition

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FLOW_CHECKPOINT_FORMAT = "roll_jepa_flowvq"
FLOW_VERSION = 1


# ---------------------------------------------------------------------------
# Small validation helpers shared by the modules below.
# ---------------------------------------------------------------------------


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_dropout(value: Any, name: str = "dropout") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [0, 1), got {value!r}")
    dropout = float(value)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value!r}")
    return dropout


def _check_context(context: torch.Tensor, context_dim: int) -> int:
    if not torch.is_tensor(context):
        raise TypeError("context must be a torch.Tensor")
    if context.ndim != 2 or context.shape[1] != context_dim:
        raise ValueError(
            f"Expected context shape [batch, {context_dim}], got {tuple(context.shape)}"
        )
    batch = int(context.shape[0])
    if batch <= 0:
        raise ValueError("context batch must be non-empty")
    return batch


def _prepare_action_chunk(
    actions: Any,
    batch: int,
    chunk: int,
    dim: int,
    *,
    name: str = "actions",
) -> torch.Tensor:
    if not torch.is_tensor(actions):
        raise TypeError(f"{name} must be a torch.Tensor")
    expected_3d = (batch, chunk, dim)
    expected_2d = (batch, chunk * dim)
    if actions.ndim == 2 and tuple(actions.shape) == expected_2d:
        return actions.reshape(batch, chunk, dim)
    if actions.ndim == 3 and tuple(actions.shape) == expected_3d:
        return actions
    raise ValueError(
        f"Expected {name} shape {expected_3d} (or flattened {expected_2d}), "
        f"got {tuple(actions.shape)}"
    )


def _prepare_times(times: Any, batch: int, device: torch.device) -> torch.Tensor:
    times = torch.as_tensor(times, dtype=torch.float32)
    if times.ndim == 0:
        times = times.expand(batch)
    elif times.ndim == 1:
        if times.shape[0] == 1 and batch != 1:
            times = times.expand(batch)
        elif times.shape[0] != batch:
            raise ValueError(f"Expected {batch} flow times, got {times.shape[0]}")
    elif times.numel() == batch:
        times = times.reshape(batch)
    else:
        raise ValueError(f"Expected {batch} flow times, got shape {tuple(times.shape)}")
    times = times.to(device=device)
    if not torch.isfinite(times).all():
        raise ValueError("flow times must be finite")
    if bool((times < 0.0).any()) or bool((times > 1.0).any()):
        raise ValueError("flow times must lie in [0, 1]")
    return times


def _validate_value_prediction(prediction: torch.Tensor, name: str) -> None:
    if not torch.is_tensor(prediction):
        raise TypeError(f"{name} prediction must be a torch.Tensor")
    if prediction.ndim != 2 or prediction.shape[1] != 1:
        raise ValueError(
            f"Expected {name} prediction shape [batch, 1], got {tuple(prediction.shape)}"
        )
    if prediction.shape[0] <= 0:
        raise ValueError(f"{name} prediction batch must be non-empty")


def _sinusoidal_time_embedding(times: torch.Tensor, time_dim: int) -> torch.Tensor:
    """OpenPI-style sinusoidal embedding of continuous times in ``[0, 1]``.

    Periods are log-spaced between 4e-3 and 4.0, so the embedding resolves both
    coarse and fine differences across the unit time interval.
    """
    half = max(time_dim // 2, 1)
    min_period, max_period = 4e-3, 4.0
    periods = torch.exp(
        torch.linspace(
            math.log(min_period),
            math.log(max_period),
            half,
            device=times.device,
            dtype=torch.float32,
        )
    )
    arguments = times.to(dtype=torch.float32)[:, None] * (2.0 * math.pi / periods)[None, :]
    embedding = torch.cat([torch.sin(arguments), torch.cos(arguments)], dim=-1)
    if embedding.shape[1] < time_dim:
        embedding = F.pad(embedding, (0, time_dim - embedding.shape[1]))
    return embedding[:, :time_dim]


# ---------------------------------------------------------------------------
# Flow-matching action expert
# ---------------------------------------------------------------------------


class FlowActionHead(nn.Module):
    """Conditional rectified-flow velocity head for normalized action chunks.

    Parameters follow the π1-style flow expert used in the complex-task study.
    The network concatenates the policy context ``[B, context_dim]``, the
    flattened noisy action chunk ``[B, chunk * dim]`` and a sinusoidal
    embedding of flow time ``t``, then predicts the velocity ``eps - x0``
    with a LayerNorm/Linear/GELU/Dropout MLP.
    """

    def __init__(
        self,
        context_dim: int = 775,
        action_chunk_size: int = 16,
        action_dim: int = 7,
        hidden_dim: int = 1024,
        depth: int = 3,
        time_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.context_dim = _validate_positive_int(context_dim, "context_dim")
        self.action_chunk_size = _validate_positive_int(
            action_chunk_size, "action_chunk_size"
        )
        self.action_dim = _validate_positive_int(action_dim, "action_dim")
        self.hidden_dim = _validate_positive_int(hidden_dim, "hidden_dim")
        self.depth = _validate_positive_int(depth, "depth")
        self.time_dim = _validate_positive_int(time_dim, "time_dim")
        self.dropout = _validate_dropout(dropout)
        self.input_dim = (
            self.context_dim
            + self.action_chunk_size * self.action_dim
            + self.time_dim
        )

        self.time_mlp = nn.Sequential(
            nn.Linear(self.time_dim, self.time_dim),
            nn.GELU(),
            nn.Linear(self.time_dim, self.time_dim),
        )

        blocks: list[nn.Module] = []
        in_dim = self.input_dim
        for _ in range(self.depth):
            blocks.extend(
                [
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, self.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(self.dropout),
                ]
            )
            in_dim = self.hidden_dim
        self.blocks = nn.Sequential(*blocks)
        self.output_norm = nn.LayerNorm(self.hidden_dim)
        self.output = nn.Linear(
            self.hidden_dim, self.action_chunk_size * self.action_dim
        )
        # Start close to the zero velocity field so the initial ODE is stable.
        nn.init.normal_(self.output.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.output.bias)

    def config_dict(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this module."""
        return {
            "context_dim": self.context_dim,
            "action_chunk_size": self.action_chunk_size,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "time_dim": self.time_dim,
            "dropout": self.dropout,
        }

    def time_embedding(self, times: torch.Tensor) -> torch.Tensor:
        """Sinusoidal time features passed through the time MLP."""
        device = self.time_mlp[0].weight.device
        dtype = self.time_mlp[0].weight.dtype
        times = torch.as_tensor(times, device=device, dtype=torch.float32)
        if times.ndim == 0:
            times = times.reshape(1)
        else:
            times = times.reshape(-1)
        embedding = _sinusoidal_time_embedding(times, self.time_dim)
        return self.time_mlp(embedding.to(dtype=dtype))

    def forward(
        self,
        context: torch.Tensor,
        noisy_actions: torch.Tensor,
        times: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the velocity field ``[B, action_chunk_size, action_dim]``."""
        batch = _check_context(context, self.context_dim)
        actions = _prepare_action_chunk(
            noisy_actions,
            batch,
            self.action_chunk_size,
            self.action_dim,
            name="noisy_actions",
        )
        device = self.output.weight.device
        dtype = self.output.weight.dtype
        times = _prepare_times(times, batch, device=device)
        context = context.to(device=device, dtype=dtype)
        actions = actions.to(device=device, dtype=dtype)
        time_features = self.time_embedding(times).to(device=device, dtype=dtype)
        hidden = torch.cat([context, actions.flatten(1), time_features], dim=1)
        hidden = self.output_norm(self.blocks(hidden))
        return self.output(hidden).reshape(
            batch, self.action_chunk_size, self.action_dim
        )

    def flow_matching_loss(
        self,
        context: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        *,
        noise: torch.Tensor | None = None,
        times: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Conditional rectified-flow MSE loss.

        ``x0 = actions`` (normalized), ``t ~ U(0, 1)``, ``eps ~ N(0, 1)``,
        ``x_t = (1 - t) * x0 + t * eps`` and the regression target is
        ``eps - x0``. When ``action_mask`` (``[B, chunk]``) is given, the MSE is
        averaged over valid action entries only; the mask applies to all action
        dimensions. ``noise`` and ``times`` can be supplied for deterministic
        tests or curriculum schedules.
        """
        batch = _check_context(context, self.context_dim)
        device = self.output.weight.device
        actions = _prepare_action_chunk(
            actions, batch, self.action_chunk_size, self.action_dim, name="actions"
        ).to(device=device)
        if not actions.is_floating_point():
            raise TypeError("actions must be a floating point tensor")

        if noise is None:
            noise = torch.randn(actions.shape, device=device, dtype=actions.dtype)
        else:
            if not torch.is_tensor(noise):
                raise TypeError("noise must be a torch.Tensor")
            if tuple(noise.shape) != tuple(actions.shape):
                raise ValueError(
                    f"Expected noise shape {tuple(actions.shape)}, got {tuple(noise.shape)}"
                )
            noise = noise.to(device=device, dtype=actions.dtype)

        if times is None:
            times = torch.rand(batch, device=device, dtype=torch.float32)
        else:
            times = _prepare_times(times, batch, device=device)

        t = times.view(batch, 1, 1)
        x_t = (1.0 - t) * actions + t * noise
        target = noise - actions
        velocity = self.forward(context, x_t, times)
        squared = (velocity.float() - target.float()).square()

        if action_mask is None:
            loss = squared.mean()
            valid_entries = batch * self.action_chunk_size * self.action_dim
        else:
            mask = torch.as_tensor(action_mask)
            if tuple(mask.shape) != (batch, self.action_chunk_size):
                raise ValueError(
                    f"Expected action_mask shape {(batch, self.action_chunk_size)}, "
                    f"got {tuple(mask.shape)}"
                )
            mask_weights = mask.to(device=device, dtype=squared.dtype).unsqueeze(-1)
            valid_entries_tensor = mask_weights.sum() * self.action_dim
            loss = (squared * mask_weights).sum() / valid_entries_tensor.clamp_min(1.0)
            valid_entries = int(round(float(valid_entries_tensor.detach().cpu())))

        info = {
            "loss": float(loss.detach().cpu()),
            "valid_entries": valid_entries,
            "mean_time": float(times.mean().detach().cpu()),
            "num_samples": batch,
        }
        return loss, info

    @staticmethod
    def _randn(
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        if generator is None:
            return torch.randn(shape, device=device, dtype=dtype)
        generator_device = getattr(generator, "device", None)
        if generator_device is not None and torch.device(generator_device) != torch.device(
            device
        ):
            return torch.randn(
                shape, device=generator_device, dtype=dtype, generator=generator
            ).to(device=device)
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    def sample(
        self,
        context: torch.Tensor,
        num_samples: int = 1,
        steps: int = 8,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Euler-integrate the flow from ``t=1`` to ``t=0``.

        Returns ``[B, num_samples, action_chunk_size, action_dim]`` in
        normalized action units. ``noise`` may be supplied with shape
        ``[B, num_samples, chunk, dim]`` or ``[B*num_samples, chunk, dim]`` (or
        ``[B, chunk, dim]`` when ``num_samples == 1``) for deterministic tests.
        The returned tensor keeps the autograd graph; wrap inference in
        ``torch.no_grad()``/``torch.inference_mode()``.
        """
        batch = _check_context(context, self.context_dim)
        num_samples = _validate_positive_int(num_samples, "num_samples")
        steps = _validate_positive_int(steps, "steps")
        device = self.output.weight.device
        weight_dtype = self.output.weight.dtype
        work_dtype = (
            torch.float32
            if weight_dtype in (torch.float16, torch.bfloat16)
            else weight_dtype
        )
        chunk, dim = self.action_chunk_size, self.action_dim

        if noise is None:
            x = self._randn((batch * num_samples, chunk, dim), device, work_dtype, generator)
        else:
            if not torch.is_tensor(noise):
                raise TypeError("noise must be a torch.Tensor")
            expected_4d = (batch, num_samples, chunk, dim)
            expected_3d = (batch * num_samples, chunk, dim)
            if noise.ndim == 4 and tuple(noise.shape) == expected_4d:
                x = noise.reshape(expected_3d)
            elif noise.ndim == 3 and tuple(noise.shape) == expected_3d:
                x = noise
            else:
                raise ValueError(
                    f"Expected noise shape {expected_4d} (or {expected_3d}; "
                    f"[batch, chunk, dim] for num_samples=1), got {tuple(noise.shape)}"
                )
            x = x.to(device=device, dtype=work_dtype)

        expanded_context = context.to(device=device, dtype=work_dtype).repeat_interleave(
            num_samples, dim=0
        )
        dt = -1.0 / steps
        for step in range(steps):
            time_value = 1.0 - step / steps
            times = torch.full(
                (batch * num_samples,), time_value, device=device, dtype=torch.float32
            )
            velocity = self.forward(expanded_context, x, times)
            x = x + dt * velocity
        return x.reshape(batch, num_samples, chunk, dim)


# ---------------------------------------------------------------------------
# V/Q value expert
# ---------------------------------------------------------------------------


class ValueExpert(nn.Module):
    """V/Q value heads over the shared policy context.

    ``forward_v(context)`` scores the state/context; ``forward_q(context,
    actions)`` scores the context with a normalized action chunk appended.
    The two heads are separate MLPs so Q learning does not overwrite V.
    """

    def __init__(
        self,
        context_dim: int = 775,
        action_chunk_size: int = 16,
        action_dim: int = 7,
        hidden_dim: int = 512,
        depth: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.context_dim = _validate_positive_int(context_dim, "context_dim")
        self.action_chunk_size = _validate_positive_int(
            action_chunk_size, "action_chunk_size"
        )
        self.action_dim = _validate_positive_int(action_dim, "action_dim")
        self.hidden_dim = _validate_positive_int(hidden_dim, "hidden_dim")
        self.depth = _validate_positive_int(depth, "depth")
        self.dropout = _validate_dropout(dropout)

        self.v_mlp = self._build_mlp(
            self.context_dim, self.hidden_dim, self.depth, self.dropout
        )
        self.v_output = nn.Linear(self.hidden_dim, 1)
        self.q_mlp = self._build_mlp(
            self.context_dim + self.action_chunk_size * self.action_dim,
            self.hidden_dim,
            self.depth,
            self.dropout,
        )
        self.q_output = nn.Linear(self.hidden_dim, 1)

    @staticmethod
    def _build_mlp(
        input_dim: int, hidden_dim: int, depth: int, dropout: float
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(depth):
            layers.extend(
                [
                    nn.LayerNorm(in_dim),
                    nn.Linear(in_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = hidden_dim
        layers.append(nn.LayerNorm(hidden_dim))
        return nn.Sequential(*layers)

    def config_dict(self) -> dict[str, Any]:
        """Constructor arguments needed to rebuild this module."""
        return {
            "context_dim": self.context_dim,
            "action_chunk_size": self.action_chunk_size,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "dropout": self.dropout,
        }

    def forward_v(self, context: torch.Tensor) -> torch.Tensor:
        """State/context value ``[B, 1]``."""
        _check_context(context, self.context_dim)
        device = self.v_output.weight.device
        dtype = self.v_output.weight.dtype
        hidden = self.v_mlp(context.to(device=device, dtype=dtype))
        return self.v_output(hidden)

    def forward_q(
        self, context: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Action-conditioned value ``[B, 1]`` for a normalized action chunk."""
        batch = _check_context(context, self.context_dim)
        actions = _prepare_action_chunk(
            actions, batch, self.action_chunk_size, self.action_dim, name="actions"
        )
        device = self.q_output.weight.device
        dtype = self.q_output.weight.dtype
        context = context.to(device=device, dtype=dtype)
        actions = actions.to(device=device, dtype=dtype)
        hidden = self.q_mlp(torch.cat([context, actions.flatten(1)], dim=1))
        return self.q_output(hidden)

    @staticmethod
    def _value_loss(
        prediction: torch.Tensor, target: torch.Tensor | float, name: str
    ) -> torch.Tensor:
        _validate_value_prediction(prediction, name)
        if not torch.is_tensor(target):
            target = torch.as_tensor(target, device=prediction.device)
        target = target.to(device=prediction.device)
        if target.ndim == 0:
            target = target.expand_as(prediction)
        if target.ndim == 1 and target.shape[0] == prediction.shape[0]:
            target = target.unsqueeze(-1)
        if tuple(target.shape) != tuple(prediction.shape):
            raise ValueError(
                f"Expected {name} target shape {tuple(prediction.shape)} "
                f"(or [batch]), got {tuple(target.shape)}"
            )
        return F.mse_loss(prediction.float(), target.float())

    @staticmethod
    def v_loss(
        v_pred: torch.Tensor, target: torch.Tensor | float
    ) -> torch.Tensor:
        """MSE loss for V predictions; ``target`` is ``[B, 1]``, ``[B]`` or scalar."""
        return ValueExpert._value_loss(v_pred, target, "V")

    @staticmethod
    def q_loss(
        q_pred: torch.Tensor, target: torch.Tensor | float
    ) -> torch.Tensor:
        """MSE loss for Q predictions; ``target`` is ``[B, 1]``, ``[B]`` or scalar."""
        return ValueExpert._value_loss(q_pred, target, "Q")


# ---------------------------------------------------------------------------
# Flow + value policy wrapper
# ---------------------------------------------------------------------------


class FlowVQPolicy(nn.Module):
    """Roll-JEPA policy with a flow-matching action expert and V/Q selection.

    The context matches the base action head input exactly::

        [features | task_projection(condition_embedding) | normalized_state]

    ``features`` are the base visual encoder outputs (384-d for the supplied
    checkpoint), the task embedding comes from the structured condition
    encoder instead of a task-ID lookup, and proprioception is normalized with
    the base policy's statistics. Default context size is therefore 775.
    """

    def __init__(
        self,
        base_model: nn.Module,
        condition_encoder: nn.Module,
        flow_head: nn.Module,
        value_expert: nn.Module | None = None,
        camera_names: Sequence[str] = ("robot0_eye_in_hand",),
        history_len: int = 1,
        flow_steps: int = 8,
        num_samples: int = 1,
        selection: str = "q",
    ) -> None:
        super().__init__()
        if not isinstance(base_model, nn.Module):
            raise TypeError("base_model must be an nn.Module")
        if not isinstance(condition_encoder, nn.Module):
            raise TypeError("condition_encoder must be an nn.Module")
        if not isinstance(flow_head, nn.Module):
            raise TypeError("flow_head must be an nn.Module")
        if value_expert is not None and not isinstance(value_expert, nn.Module):
            raise TypeError("value_expert must be an nn.Module or None")

        for attr in ("encode", "task_projection", "normalize_state", "denormalize_action"):
            if not hasattr(base_model, attr):
                raise TypeError(f"base_model must define {attr}()")
        for attr in ("forward_conditions", "embed_dim"):
            if not hasattr(condition_encoder, attr):
                raise TypeError(f"condition_encoder must define {attr}")
        for module, label in (
            (flow_head, "flow_head"),
            (value_expert, "value_expert"),
        ):
            if module is None:
                continue
            for attr in ("context_dim", "action_chunk_size", "action_dim"):
                if not hasattr(module, attr):
                    raise TypeError(f"{label} must define {attr}")

        camera_names = tuple(camera_names)
        if not camera_names or not all(isinstance(name, str) for name in camera_names):
            raise ValueError("camera_names must be a non-empty sequence of strings")
        if (
            isinstance(history_len, bool)
            or not isinstance(history_len, int)
            or history_len != 1
        ):
            raise ValueError(
                f"FlowVQPolicy supports history_len=1 only, got {history_len!r}"
            )
        flow_steps = _validate_positive_int(flow_steps, "flow_steps")
        num_samples = _validate_positive_int(num_samples, "num_samples")
        if selection not in ("q", "first"):
            raise ValueError(
                f"selection must be 'q' or 'first', got {selection!r}"
            )

        self.base_model = base_model
        self.condition_encoder = condition_encoder
        self.flow_head = flow_head
        self.value_expert = value_expert
        self.camera_names = camera_names
        self.history_len = int(history_len)
        self.flow_steps = flow_steps
        self.num_samples = num_samples
        self.selection = selection

        self.embed_dim = int(base_model.embed_dim)
        self.action_chunk_size = int(base_model.action_chunk_size)
        self.action_dim = int(base_model.action_dim)
        self.use_proprio = bool(getattr(base_model, "use_proprio", False))
        if int(condition_encoder.embed_dim) != self.embed_dim:
            raise ValueError(
                f"Condition encoder outputs {condition_encoder.embed_dim}-d vectors but "
                f"Roll-JEPA expects {self.embed_dim}-d task embeddings"
            )
        num_cameras = int(getattr(base_model, "num_cameras", len(camera_names)))
        if len(camera_names) != num_cameras:
            raise ValueError(
                f"camera_names has {len(camera_names)} entries but base_model expects "
                f"{num_cameras} camera view(s)"
            )
        latent_dim = int(
            getattr(base_model, "latent_dim", num_cameras * self.embed_dim)
        )
        self.state_dim = (
            int(getattr(base_model, "state_dim", 0)) if self.use_proprio else 0
        )
        expected_context_dim = latent_dim + self.embed_dim + self.state_dim
        declared_context_dim = int(
            getattr(base_model, "action_mlp_input_dim", expected_context_dim)
        )
        if declared_context_dim != expected_context_dim:
            raise ValueError(
                f"base_model.action_mlp_input_dim={declared_context_dim} does not match "
                f"the context this wrapper builds ({expected_context_dim})"
            )
        self.context_dim = expected_context_dim

        if int(flow_head.context_dim) != self.context_dim:
            raise ValueError(
                f"flow_head.context_dim={flow_head.context_dim} does not match the "
                f"policy context dimension {self.context_dim}"
            )
        if int(flow_head.action_chunk_size) != self.action_chunk_size:
            raise ValueError(
                f"flow_head.action_chunk_size={flow_head.action_chunk_size} does not "
                f"match base_model.action_chunk_size={self.action_chunk_size}"
            )
        if int(flow_head.action_dim) != self.action_dim:
            raise ValueError(
                f"flow_head.action_dim={flow_head.action_dim} does not match "
                f"base_model.action_dim={self.action_dim}"
            )
        if value_expert is not None:
            if int(value_expert.context_dim) != self.context_dim:
                raise ValueError(
                    f"value_expert.context_dim={value_expert.context_dim} does not match "
                    f"the policy context dimension {self.context_dim}"
                )
            if int(value_expert.action_chunk_size) != self.action_chunk_size:
                raise ValueError(
                    f"value_expert.action_chunk_size={value_expert.action_chunk_size} "
                    f"does not match base_model.action_chunk_size={self.action_chunk_size}"
                )
            if int(value_expert.action_dim) != self.action_dim:
                raise ValueError(
                    f"value_expert.action_dim={value_expert.action_dim} does not match "
                    f"base_model.action_dim={self.action_dim}"
                )

    # -- properties / metadata ------------------------------------------------

    @property
    def device(self) -> torch.device:
        return self._base_device()

    def _base_device(self) -> torch.device:
        action_min = getattr(self.base_model, "action_min", None)
        if isinstance(action_min, torch.Tensor):
            return action_min.device
        return next(self.base_model.parameters()).device

    def config_dict(self) -> dict[str, Any]:
        """Policy-level configuration (base/encoder/flow/value are separate)."""
        return {
            "policy_type": "flow_vq",
            "camera_names": list(self.camera_names),
            "history_len": self.history_len,
            "flow_steps": self.flow_steps,
            "num_samples": self.num_samples,
            "selection": self.selection,
            "context_dim": self.context_dim,
            "action_chunk_size": self.action_chunk_size,
            "action_dim": self.action_dim,
        }

    def encode_conditions(
        self,
        conditions: Sequence[StructuredCondition],
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        return self.condition_encoder.forward_conditions(
            conditions, device=device or self.device
        )

    # -- context construction -------------------------------------------------

    def _prepare_pixel_values(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(pixel_values):
            raise TypeError("pixel_values must be a torch.Tensor")
        if pixel_values.ndim == 6:
            if pixel_values.shape[1] != self.history_len:
                raise ValueError(
                    f"Expected {self.history_len} history frame(s), got "
                    f"{pixel_values.shape[1]}"
                )
            pixel_values = pixel_values[:, 0]
        elif pixel_values.ndim == 5:
            pass
        else:
            raise ValueError(
                "pixel_values must have shape [B, T, C, 3, H, W] or [B, C, 3, H, W], "
                f"got {tuple(pixel_values.shape)}"
            )
        if pixel_values.shape[1] != len(self.camera_names):
            raise ValueError(
                f"Expected {len(self.camera_names)} camera view(s) "
                f"{self.camera_names}, got {pixel_values.shape[1]}"
            )
        if pixel_values.shape[2] != 3:
            raise ValueError(
                f"pixel_values must have 3 RGB channels, got {pixel_values.shape[2]}"
            )
        return pixel_values.to(device=self.device)

    def _project_task_embedding(
        self, task_embedding: torch.Tensor, features: torch.Tensor
    ) -> torch.Tensor:
        expected = (features.shape[0], self.embed_dim)
        if not torch.is_tensor(task_embedding):
            raise TypeError("task_embedding must be a torch.Tensor")
        if tuple(task_embedding.shape) != expected:
            raise ValueError(
                f"Expected task_embedding shape {expected}, got "
                f"{tuple(task_embedding.shape)}"
            )
        projection = self.base_model.task_projection
        weight = projection.weight
        task_embedding = task_embedding.to(device=weight.device, dtype=weight.dtype)
        task_features = projection(task_embedding)
        return task_features.to(device=features.device, dtype=features.dtype)

    def _assemble_context(
        self,
        features: torch.Tensor,
        state: torch.Tensor | None,
        task_embedding: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.is_tensor(features) or features.ndim != 2:
            raise ValueError("features must be a tensor with shape [batch, features]")
        batch = features.shape[0]
        task_features = self._project_task_embedding(task_embedding, features)
        parts = [features, task_features]
        if self.use_proprio:
            if state is None:
                raise ValueError(
                    "state is required when base_model.use_proprio is True"
                )
            if not torch.is_tensor(state):
                raise TypeError("state must be a torch.Tensor")
            state = state.to(device=features.device)
            if state.ndim < 2:
                raise ValueError(
                    f"Expected state shape [{batch}, {self.state_dim}] or "
                    f"[{batch}, 1, {self.state_dim}], got {tuple(state.shape)}"
                )
            state_flat = state.reshape(state.shape[0], -1)
            if tuple(state_flat.shape) != (batch, self.state_dim):
                raise ValueError(
                    f"Expected state shape [{batch}, {self.state_dim}] or "
                    f"[{batch}, 1, {self.state_dim}], got {tuple(state.shape)}"
                )
            state_norm = self.base_model.normalize_state(state_flat).to(
                device=features.device, dtype=features.dtype
            )
            parts.append(state_norm)
        context = torch.cat(parts, dim=1)
        if context.shape[1] != self.context_dim:
            raise RuntimeError(
                f"Built context of dimension {context.shape[1]}, expected "
                f"{self.context_dim}"
            )
        return context

    def build_context(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None = None,
        conditions: Sequence[StructuredCondition] | None = None,
        *,
        task_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build the base action-head input context ``[B, context_dim]``.

        Provide exactly one of ``conditions`` (structured conditions, encoded by
        the condition encoder) or ``task_embedding`` (precomputed ``[B, 384]``
        embeddings, e.g. cached during training). For a base policy with
        proprioception, ``state`` is normalized with the base statistics.
        """
        if (conditions is None) == (task_embedding is None):
            raise ValueError("Provide exactly one of conditions or task_embedding")
        prepared = self._prepare_pixel_values(pixel_values)
        features = self.base_model.encode(prepared)
        if task_embedding is None:
            try:
                count = len(conditions)
            except TypeError as error:
                raise TypeError(
                    "conditions must be a sized sequence of StructuredCondition"
                ) from error
            if count != features.shape[0]:
                raise ValueError(
                    f"Got {count} conditions for a batch of {features.shape[0]}"
                )
            task_embedding = self.condition_encoder.forward_conditions(
                conditions, device=features.device
            )
        return self._assemble_context(features, state, task_embedding)

    def context_from_batch(
        self,
        batch: Mapping[str, torch.Tensor],
        conditions: Sequence[StructuredCondition] | None = None,
        *,
        task_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Training helper: build context from a batch mapping.

        ``batch["pixel_values"]`` may be ``[B, C, 3, H, W]`` or
        ``[B, 1, C, 3, H, W]``; ``batch["state"]`` is used when the base policy
        uses proprioception. Pass either ``conditions`` or ``task_embedding``.
        """
        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping containing 'pixel_values'")
        if "pixel_values" not in batch:
            raise KeyError("batch is missing 'pixel_values'")
        state = batch.get("state") if self.use_proprio else None
        return self.build_context(
            batch["pixel_values"], state, conditions, task_embedding=task_embedding
        )

    # -- inference ------------------------------------------------------------

    def sample_candidates(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
    ) -> torch.Tensor:
        """Sample ``[B, num_samples, chunk, dim]`` normalized candidate chunks."""
        context = self.build_context(pixel_values, state, conditions)
        return self.flow_head.sample(
            context, num_samples=self.num_samples, steps=self.flow_steps
        )

    def _select_actions(self, context: torch.Tensor) -> torch.Tensor:
        batch = context.shape[0]
        candidates = self.flow_head.sample(
            context, num_samples=self.num_samples, steps=self.flow_steps
        )
        expected = (
            batch,
            self.num_samples,
            self.action_chunk_size,
            self.action_dim,
        )
        if tuple(candidates.shape) != expected:
            raise RuntimeError(
                f"Flow head returned candidates with shape {tuple(candidates.shape)}, "
                f"expected {expected}"
            )
        if self.num_samples == 1 or self.selection == "first":
            return candidates[:, 0]
        if self.value_expert is None:
            raise ValueError(
                "num_samples > 1 with selection='q' requires a value_expert"
            )
        flat_context = context.repeat_interleave(self.num_samples, dim=0)
        flat_actions = candidates.reshape(
            batch * self.num_samples, self.action_chunk_size, self.action_dim
        )
        scores = self.value_expert.forward_q(flat_context, flat_actions)
        if scores.numel() != batch * self.num_samples:
            raise RuntimeError(
                f"Value expert returned {scores.numel()} scores for "
                f"{batch * self.num_samples} candidates"
            )
        scores = scores.reshape(batch, self.num_samples)
        best = scores.argmax(dim=1).to(device=candidates.device)
        selected = candidates[
            torch.arange(batch, device=candidates.device), best
        ]
        return selected

    def predict_action(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor | None,
        conditions: Sequence[StructuredCondition],
    ) -> torch.Tensor:
        """Return a normalized action chunk ``[B, 16, 7]`` (tiny models: chunk)."""
        context = self.build_context(pixel_values, state, conditions)
        return self._select_actions(context)

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.base_model.normalize_action(action)

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.base_model.denormalize_action(action)


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().to("cpu") for key, value in module.state_dict().items()
    }


def _base_config_without_pretrained(base_model: nn.Module) -> dict[str, Any]:
    raw_config = getattr(base_model, "config", None)
    if raw_config is None:
        raise ValueError(
            "base_model.config is required to save a self-contained checkpoint"
        )
    resolved = OmegaConf.to_container(OmegaConf.create(raw_config), resolve=True)
    copied = OmegaConf.create(resolved)
    if "model" in copied and "vision_encoder" in copied.model:
        copied.model.vision_encoder.pretrained = False
    return OmegaConf.to_container(copied, resolve=True)


def _load_strict(
    module: nn.Module, state_dict: Mapping[str, torch.Tensor] | None, label: str
) -> None:
    if state_dict is None:
        raise ValueError(f"Checkpoint is missing the {label} state dict")
    missing, unexpected = module.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"{label} mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )


def save_flow_checkpoint(
    path: str | Path,
    policy: FlowVQPolicy,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a self-contained flow + value checkpoint (``roll_jepa_flowvq`` v1)."""
    for name in ("base_model", "condition_encoder", "flow_head"):
        if not hasattr(policy, name):
            raise TypeError(f"policy must define {name}")
    base_model = policy.base_model
    encoder = policy.condition_encoder
    flow_head = policy.flow_head
    value_expert = getattr(policy, "value_expert", None)
    for module, label in (
        (base_model, "base_model"),
        (encoder, "condition_encoder"),
        (flow_head, "flow_head"),
    ):
        if not isinstance(module, nn.Module):
            raise TypeError(f"{label} must be an nn.Module")
    if value_expert is not None and not isinstance(value_expert, nn.Module):
        raise TypeError("value_expert must be an nn.Module or None")
    if not hasattr(base_model, "task_names"):
        raise ValueError("base_model.task_names is required to save a checkpoint")

    base_config = _base_config_without_pretrained(base_model)
    sampling_config = {
        "flow_steps": int(getattr(policy, "flow_steps", 8)),
        "num_samples": int(getattr(policy, "num_samples", 1)),
        "selection": str(getattr(policy, "selection", "q")),
        "camera_names": list(
            getattr(
                policy,
                "camera_names",
                getattr(base_model, "camera_names", ()),
            )
        ),
        "history_len": int(getattr(policy, "history_len", 1)),
    }
    payload: dict[str, Any] = {
        "format": FLOW_CHECKPOINT_FORMAT,
        "version": FLOW_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_config": base_config,
        "base_task_names": list(base_model.task_names),
        "base_model_state_dict": _cpu_state_dict(base_model),
        "encoder_config": encoder.config_dict(),
        "encoder_state_dict": _cpu_state_dict(encoder),
        "flow_config": flow_head.config_dict(),
        "flow_state_dict": _cpu_state_dict(flow_head),
        "sampling_config": sampling_config,
        "metadata": dict(metadata or {}),
    }
    if value_expert is not None:
        payload["value_config"] = value_expert.config_dict()
        payload["value_state_dict"] = _cpu_state_dict(value_expert)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return destination


def load_flow_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
    norm_stats_path: str | Path | None = None,
) -> tuple[Any, FlowVQPolicy, dict[str, Any]]:
    """Load a ``roll_jepa_flowvq`` checkpoint in eval mode.

    Returns ``(base_config, policy, metadata)``. The base policy, condition
    encoder (MLP or additive), flow head and optional value expert are rebuilt
    from their stored configs and loaded strictly. Normalization statistics are
    resolved from the saved base config (relative paths are tried against the
    project root); pass ``norm_stats_path`` to override them on another host.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != FLOW_CHECKPOINT_FORMAT:
        raise ValueError("Not a Roll-JEPA flow-VQ checkpoint")
    if payload.get("version") != FLOW_VERSION:
        raise ValueError(
            f"Unsupported flow-VQ checkpoint version: {payload.get('version')}"
        )
    for key in (
        "base_config",
        "base_task_names",
        "base_model_state_dict",
        "encoder_config",
        "encoder_state_dict",
        "flow_config",
        "flow_state_dict",
    ):
        if key not in payload:
            raise ValueError(f"Flow-VQ checkpoint is missing {key!r}")

    config = OmegaConf.create(payload["base_config"])
    if norm_stats_path is not None:
        config.dataset.norm_stats_path = str(norm_stats_path)
    stats_path = Path(config.dataset.norm_stats_path).expanduser()
    if not stats_path.is_absolute() and not stats_path.exists():
        candidate = PROJECT_ROOT / stats_path
        if candidate.exists():
            config.dataset.norm_stats_path = str(candidate.resolve())
    if "model" in config and "vision_encoder" in config.model:
        config.model.vision_encoder.pretrained = False

    from models.policy import create_jepa_model

    task_names = list(payload["base_task_names"])
    base_model = create_jepa_model(
        config, task_names, config.dataset.norm_stats_path
    )
    _load_strict(base_model, payload["base_model_state_dict"], "Base model")
    target_device = torch.device(device)
    base_model.to(device=target_device, dtype=torch.float32).eval()

    encoder = create_condition_encoder(payload["encoder_config"])
    _load_strict(encoder, payload["encoder_state_dict"], "Condition encoder")
    encoder.to(device=target_device, dtype=torch.float32).eval()

    flow_head = FlowActionHead(**dict(payload["flow_config"]))
    _load_strict(flow_head, payload["flow_state_dict"], "Flow head")
    flow_head.to(device=target_device, dtype=torch.float32).eval()

    value_expert: ValueExpert | None = None
    value_config = payload.get("value_config")
    if value_config is not None:
        value_expert = ValueExpert(**dict(value_config))
        _load_strict(value_expert, payload.get("value_state_dict"), "Value expert")
        value_expert.to(device=target_device, dtype=torch.float32).eval()

    sampling = dict(payload.get("sampling_config") or {})
    camera_names = tuple(
        sampling.get("camera_names")
        or getattr(base_model, "camera_names", ("robot0_eye_in_hand",))
    )
    policy = FlowVQPolicy(
        base_model=base_model,
        condition_encoder=encoder,
        flow_head=flow_head,
        value_expert=value_expert,
        camera_names=camera_names,
        history_len=int(sampling.get("history_len", 1)),
        flow_steps=int(sampling.get("flow_steps", 8)),
        num_samples=int(sampling.get("num_samples", 1)),
        selection=str(sampling.get("selection", "q")),
    )
    policy.eval()
    metadata = dict(payload.get("metadata") or {})
    return config, policy, metadata


__all__ = [
    "FLOW_CHECKPOINT_FORMAT",
    "FLOW_VERSION",
    "FlowActionHead",
    "FlowVQPolicy",
    "ValueExpert",
    "load_flow_checkpoint",
    "save_flow_checkpoint",
]
