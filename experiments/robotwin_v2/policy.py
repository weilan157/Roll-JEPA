"""Roll-JEPA V2 policy: SigLIP 2 + task-guided fusion + bimanual actions + JEPA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from .action import BimanualActionHead
from .backbone import SigLIP2Backbone
from .dynamics import DynamicsPredictor
from .fusion import TaskGuidedFusionAdapter
from .losses import action_chunk_loss, jepa_world_loss
from .progress import ProgressHead, ProgressOutput, progress_loss
from .schema import TaskPlan
from .state import BimanualStateEncoder, PreviousActionEncoder
from .text import (
    FIELD_VOCABS,
    PlanSemanticEncoder,
    build_role_phrases,
    field_ids_for_step,
    tokenize_role_phrases,
)

DEFAULT_LAMBDAS = {
    "action": 1.0,
    "next_action": 1.0,
    "jepa": 0.5,
    "progress": 0.1,
    "grounding": 0.0,
}


def _cfg_get(config: Any, dotted: str, default: Any = None) -> Any:
    current = config
    for part in dotted.split("."):
        if current is None:
            return default
        if hasattr(current, "get"):
            current = current.get(part, None)
        else:
            current = getattr(current, part, None)
    return default if current is None else current


def load_robotwin_bounds(path: str | Path) -> dict[str, torch.Tensor]:
    """Load action/state normalization bounds from the RoboTwin stats JSON."""
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    stats = payload.get("robotwin2", payload)
    action = stats.get("action")
    state = stats.get("state") or stats.get("proprio")
    if action is None or state is None:
        raise ValueError(f"{path} does not contain robotwin2 action/state bounds")
    return {
        "action_min": torch.tensor(action["min"], dtype=torch.float32).reshape(-1),
        "action_max": torch.tensor(action["max"], dtype=torch.float32).reshape(-1),
        "state_min": torch.tensor(state["min"], dtype=torch.float32).reshape(-1),
        "state_max": torch.tensor(state["max"], dtype=torch.float32).reshape(-1),
    }


def _normalize_values(values: torch.Tensor, minimum: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
    values = values.float()
    denominator = (maximum.float() - minimum.float()).clamp_min(1e-6)
    return 2.0 * (values - minimum.float()) / denominator - 1.0


def _denormalize_values(values: torch.Tensor, minimum: torch.Tensor, maximum: torch.Tensor) -> torch.Tensor:
    denominator = (maximum.float() - minimum.float()).clamp_min(1e-6)
    return (values.float() + 1.0) * 0.5 * denominator + minimum.float()


class RollJEPAV2Policy(nn.Module):
    """V2 policy.

    Inputs are already patchified SigLIP 2 tensors, normalized bimanual state
    bounds are handled internally, and semantics come from role phrases plus
    structured fields.  The same forward computes current-action, next-action,
    JEPA and (when labels exist) progress losses.
    """

    def __init__(
        self,
        *,
        backbone: SigLIP2Backbone,
        semantic_encoder: PlanSemanticEncoder,
        fusion: TaskGuidedFusionAdapter,
        state_encoder: BimanualStateEncoder,
        previous_action_encoder: PreviousActionEncoder | None = None,
        action_head: BimanualActionHead,
        dynamics: DynamicsPredictor,
        progress_head: ProgressHead | None,
        action_min: torch.Tensor,
        action_max: torch.Tensor,
        state_min: torch.Tensor | None = None,
        state_max: torch.Tensor | None = None,
        action_chunk_size: int = 32,
        action_dim: int = 14,
        use_proprio: bool = True,
        semantic_mode: str = "normal",
        gripper_loss_weight: float = 0.2,
        action_loss_type: str = "l1",
        use_action_mask: bool = True,
        lambdas: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.semantic_encoder = semantic_encoder
        self.fusion = fusion
        self.state_encoder = state_encoder
        self.previous_action_encoder = previous_action_encoder
        self.action_head = action_head
        self.dynamics = dynamics
        self.progress_head = progress_head
        self.action_chunk_size = int(action_chunk_size)
        self.action_dim = int(action_dim)
        self.use_proprio = bool(use_proprio)
        self.semantic_mode = str(semantic_mode)
        if self.semantic_mode not in ("normal", "none"):
            raise ValueError(
                f"semantic_mode must be 'normal' or 'none', got {self.semantic_mode!r}"
            )
        self.gripper_loss_weight = float(gripper_loss_weight)
        self.action_loss_type = action_loss_type
        self.use_action_mask = bool(use_action_mask)
        self.lambdas = {**DEFAULT_LAMBDAS, **dict(lambdas or {})}

        # ---- structural validation -------------------------------------
        if not self.use_proprio:
            raise ValueError("Roll-JEPA V2 requires proprioceptive state")
        if state_min is None or state_max is None:
            raise ValueError("state_min/state_max are required when use_proprio=True")
        if backbone.vision_dim != fusion.vision_dim:
            raise ValueError(
                f"backbone.vision_dim={backbone.vision_dim} != fusion.vision_dim={fusion.vision_dim}"
            )
        if backbone.text_dim != semantic_encoder.text_dim:
            raise ValueError(
                f"backbone.text_dim={backbone.text_dim} != semantic_encoder.text_dim={semantic_encoder.text_dim}"
            )
        if semantic_encoder.model_dim != fusion.model_dim:
            raise ValueError("semantic model_dim must match fusion model_dim")
        history_dim = (
            previous_action_encoder.output_dim
            if previous_action_encoder is not None
            else 0
        )
        expected_action_input = 4 * fusion.model_dim + state_encoder.output_dim + history_dim
        if action_head.input_dim != expected_action_input:
            raise ValueError(
                f"action head input_dim={action_head.input_dim}, expected {expected_action_input}"
            )
        if action_head.action_chunk_size != self.action_chunk_size or action_head.action_dim != self.action_dim:
            raise ValueError("action head chunk/action dimensions disagree with policy")
        expected_world_dim = fusion.model_dim + state_encoder.output_dim
        if dynamics.world_dim != expected_world_dim:
            raise ValueError(
                f"dynamics.world_dim={dynamics.world_dim}, expected {expected_world_dim}"
            )
        if dynamics.action_dim != self.action_dim:
            raise ValueError("dynamics action_dim must match policy action_dim")
        if dynamics.max_horizon > self.action_chunk_size:
            raise ValueError("dynamics max horizon exceeds action chunk size")
        if progress_head is not None and progress_head.input_dim != action_head.input_dim:
            raise ValueError("progress head input_dim must match action head input_dim")
        if float(self.lambdas.get("grounding", 0.0)) != 0.0:
            raise NotImplementedError(
                "Grounding loss is intentionally disabled in V2.0; set lambdas.grounding=0"
            )
        if any(float(value) < 0 for value in self.lambdas.values()):
            raise ValueError("loss lambdas must be non-negative")

        self.register_buffer(
            "action_min",
            torch.as_tensor(action_min, dtype=torch.float32).reshape(-1),
            persistent=True,
        )
        self.register_buffer(
            "action_max",
            torch.as_tensor(action_max, dtype=torch.float32).reshape(-1),
            persistent=True,
        )
        self.register_buffer(
            "state_min",
            torch.as_tensor(state_min, dtype=torch.float32).reshape(-1),
            persistent=True,
        )
        self.register_buffer(
            "state_max",
            torch.as_tensor(state_max, dtype=torch.float32).reshape(-1),
            persistent=True,
        )
        if self.action_min.numel() != self.action_dim or self.action_max.numel() != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action bounds")
        expected_state_dim = state_encoder.num_arms * state_encoder.per_arm_dim
        if self.state_min.numel() != expected_state_dim or self.state_max.numel() != expected_state_dim:
            raise ValueError(f"Expected {expected_state_dim} state bounds")

    @property
    def uses_action_history(self) -> bool:
        return self.previous_action_encoder is not None

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return _normalize_values(action, self.action_min, self.action_max)

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return _denormalize_values(action, self.action_min, self.action_max)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        return _normalize_values(state, self.state_min, self.state_max)

    def denormalize_state(self, state: torch.Tensor) -> torch.Tensor:
        return _denormalize_values(state, self.state_min, self.state_max)

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------
    def encode_semantics(
        self,
        *,
        phrase_embeddings: torch.Tensor | None = None,
        role_input_ids: torch.Tensor | None = None,
        role_attention_mask: torch.Tensor | None = None,
        field_ids: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.semantic_mode == "none":
            reference = phrase_embeddings if phrase_embeddings is not None else role_input_ids
            if reference is None:
                raise ValueError("semantic_mode='none' still requires a batch reference")
            zeros = torch.zeros(
                int(reference.shape[0]),
                3,
                self.backbone.text_dim,
                device=reference.device,
                dtype=torch.float32,
            )
            # No task text and no structured fields: the semantic tokens become
            # learned role biases only.  This is the "w/o language guidance"
            # ablation; the SigLIP text tower is intentionally bypassed.
            return self.semantic_encoder(zeros, None)
        if phrase_embeddings is None:
            if role_input_ids is None:
                raise ValueError("Provide phrase_embeddings or role_input_ids")
            if role_input_ids.ndim != 3 or role_input_ids.shape[1] != 3:
                raise ValueError(
                    f"role_input_ids must be [B, 3, L], got {tuple(role_input_ids.shape)}"
                )
            batch, roles, length = role_input_ids.shape
            flat_ids = role_input_ids.reshape(batch * roles, length)
            flat_mask = (
                role_attention_mask.reshape(batch * roles, length)
                if role_attention_mask is not None
                else None
            )
            text = self.backbone.encode_text(flat_ids, flat_mask)
            phrase_embeddings = text.pooled.reshape(batch, roles, -1)
        if phrase_embeddings.shape[-1] != self.backbone.text_dim:
            raise ValueError(
                f"Expected text_dim={self.backbone.text_dim}, got {phrase_embeddings.shape[-1]}"
            )
        return self.semantic_encoder(phrase_embeddings, field_ids)

    def _encode_observation(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        semantic_tokens: torch.Tensor,
        *,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
        previous_action: torch.Tensor | None = None,
        previous_action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        vision = self.backbone.encode_vision(
            pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )
        fused = self.fusion(vision.patch_tokens, semantic_tokens, vision.mask)
        robot = self.state_encoder(self.normalize_state(state))
        robot_flat = robot["flat"]
        history = None
        if self.previous_action_encoder is not None:
            if previous_action is None:
                raise ValueError(
                    "previous_action is required when action_history is enabled"
                )
            history = self.previous_action_encoder(
                self.normalize_action(previous_action),
                previous_action_mask,
            )
        joint_parts = [
            fused["source"],
            fused["target"],
            fused["scene"],
            fused["task"],
            robot_flat,
        ]
        if history is not None:
            joint_parts.append(history)
        joint = torch.cat(joint_parts, dim=-1)
        world = torch.cat([fused["scene"], robot_flat], dim=-1)
        return {
            "joint": joint,
            "world": world,
            "scene": fused["scene"],
            "source": fused["source"],
            "target": fused["target"],
            "task": fused["task"],
            "robot_state": robot_flat,
            "robot_arms": robot["per_arm"],
            "previous_action_embedding": history,
            "vision": vision,
            "fusion": fused,
        }

    def encode(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        *,
        phrase_embeddings: torch.Tensor | None = None,
        role_input_ids: torch.Tensor | None = None,
        role_attention_mask: torch.Tensor | None = None,
        field_ids: Mapping[str, torch.Tensor] | None = None,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
        previous_action: torch.Tensor | None = None,
        previous_action_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        semantics = self.encode_semantics(
            phrase_embeddings=phrase_embeddings,
            role_input_ids=role_input_ids,
            role_attention_mask=role_attention_mask,
            field_ids=field_ids,
        )
        return self._encode_observation(
            pixel_values,
            state,
            semantics,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
            previous_action=previous_action,
            previous_action_mask=previous_action_mask,
        )

    # ------------------------------------------------------------------
    # Inference convenience
    # ------------------------------------------------------------------
    def predict(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        *,
        phrase_embeddings: torch.Tensor | None = None,
        role_input_ids: torch.Tensor | None = None,
        role_attention_mask: torch.Tensor | None = None,
        field_ids: Mapping[str, torch.Tensor] | None = None,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
        previous_action: torch.Tensor | None = None,
        previous_action_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        encoded = self.encode(
            pixel_values,
            state,
            phrase_embeddings=phrase_embeddings,
            role_input_ids=role_input_ids,
            role_attention_mask=role_attention_mask,
            field_ids=field_ids,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
            previous_action=previous_action,
            previous_action_mask=previous_action_mask,
        )
        action = self.action_head(encoded["joint"])
        progress = self.progress_head(encoded["joint"]) if self.progress_head is not None else None
        return {
            "action": action,
            "progress": progress,
            **encoded,
        }

    def predict_action(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.predict(pixel_values, state, **kwargs)["action"]

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def forward(
        self,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        *,
        phrase_embeddings: torch.Tensor | None = None,
        role_input_ids: torch.Tensor | None = None,
        role_attention_mask: torch.Tensor | None = None,
        field_ids: Mapping[str, torch.Tensor] | None = None,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
        previous_action: torch.Tensor | None = None,
        previous_action_mask: torch.Tensor | None = None,
        action_sequence: torch.Tensor | None = None,
        action_mask: torch.Tensor | None = None,
        future_pixel_values: torch.Tensor | None = None,
        future_state: torch.Tensor | None = None,
        future_pixel_attention_mask: torch.Tensor | None = None,
        future_spatial_shapes: torch.Tensor | None = None,
        next_previous_action: torch.Tensor | None = None,
        next_previous_action_mask: torch.Tensor | None = None,
        next_action_sequence: torch.Tensor | None = None,
        next_action_mask: torch.Tensor | None = None,
        future_observation_mask: torch.Tensor | None = None,
        future_world_targets: Mapping[int, torch.Tensor] | None = None,
        progress_labels: torch.Tensor | None = None,
        completion_targets: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        semantics = self.encode_semantics(
            phrase_embeddings=phrase_embeddings,
            role_input_ids=role_input_ids,
            role_attention_mask=role_attention_mask,
            field_ids=field_ids,
        )
        current = self._encode_observation(
            pixel_values,
            state,
            semantics,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
            previous_action=previous_action,
            previous_action_mask=previous_action_mask,
        )
        joint = current["joint"]
        world = current["world"]
        action_prediction = self.action_head(joint)
        progress_output: ProgressOutput | None = (
            self.progress_head(joint) if self.progress_head is not None else None
        )
        result: dict[str, Any] = {
            **current,
            "action": action_prediction,
            "progress": progress_output,
            "next_action": None,
            "jepa_predictions": None,
            "future_world": None,
            "loss": None,
            "losses": {},
        }
        losses: dict[str, torch.Tensor] = {}
        total: torch.Tensor | None = None

        normalized_action = None
        if action_sequence is not None:
            normalized_action = self.normalize_action(action_sequence)
            if normalized_action.shape[1:] != (self.action_chunk_size, self.action_dim):
                raise ValueError(
                    f"Expected action_sequence [B, {self.action_chunk_size}, {self.action_dim}], "
                    f"got {tuple(normalized_action.shape)}"
                )
            if action_mask is None:
                action_mask = torch.ones(
                    normalized_action.shape[:2], dtype=torch.bool, device=normalized_action.device
                )
            action_loss = action_chunk_loss(
                action_prediction,
                normalized_action,
                action_mask,
                loss_type=self.action_loss_type,
                use_action_mask=self.use_action_mask,
                gripper_loss_weight=self.gripper_loss_weight,
            )
            losses["action"] = action_loss
            total = (
                self.lambdas["action"] * action_loss
                if total is None
                else total + self.lambdas["action"] * action_loss
            )

        # Ablations set auxiliary lambdas to zero.  Skip the corresponding
        # heads and targets entirely so "lambda=0" is a real compute and
        # gradient ablation, not merely a multiplied-out loss term.
        use_next_action = (
            next_action_sequence is not None and self.lambdas["next_action"] > 0
        )
        has_jepa_targets = future_world_targets is not None or (
            future_pixel_values is not None
            and future_state is not None
            and 32 in self.dynamics.horizons
        )
        use_jepa = self.lambdas["jepa"] > 0 and has_jepa_targets
        needs_future_encoding = use_next_action or (
            use_jepa and future_world_targets is None
        )
        future_world = None
        if needs_future_encoding:
            if future_pixel_values is None or future_state is None:
                raise ValueError(
                    "future_pixel_values and future_state are both required for future losses"
                )
            future_history = next_previous_action
            future_history_mask = next_previous_action_mask
            if self.uses_action_history and future_history is None:
                if use_next_action:
                    raise ValueError(
                        "next_previous_action is required when action_history is enabled"
                    )
                future_history = torch.zeros(
                    future_state.shape[0],
                    self.action_dim,
                    dtype=future_state.dtype,
                    device=future_state.device,
                )
            future = self._encode_observation(
                future_pixel_values,
                future_state,
                semantics,
                pixel_attention_mask=future_pixel_attention_mask,
                spatial_shapes=future_spatial_shapes,
                previous_action=future_history,
                previous_action_mask=future_history_mask,
            )
            future_world = future["world"]
            result["future_world"] = future_world
            if use_next_action:
                next_prediction = self.action_head(future["joint"])
                result["next_action"] = next_prediction
                next_normalized = self.normalize_action(next_action_sequence)
                if next_normalized.shape[1:] != (self.action_chunk_size, self.action_dim):
                    raise ValueError("next_action_sequence has an invalid shape")
                if next_action_mask is None:
                    next_action_mask = torch.ones(
                        next_normalized.shape[:2], dtype=torch.bool, device=next_normalized.device
                    )
                next_loss = action_chunk_loss(
                    next_prediction,
                    next_normalized,
                    next_action_mask,
                    loss_type=self.action_loss_type,
                    use_action_mask=self.use_action_mask,
                    gripper_loss_weight=self.gripper_loss_weight,
                )
                losses["next_action"] = next_loss
                total = (
                    self.lambdas["next_action"] * next_loss
                    if total is None
                    else total + self.lambdas["next_action"] * next_loss
                )

        if use_jepa:
            targets: dict[int, torch.Tensor] = {}
            if future_world_targets is not None:
                targets.update({int(h): target for h, target in future_world_targets.items()})
            elif future_world is not None:
                targets[32] = future_world
            if not targets:
                raise ValueError("JEPA is enabled but no future world targets are available")
            if normalized_action is None:
                raise ValueError(
                    "action_sequence is required as the JEPA action condition when future targets exist"
                )
            predictions = self.dynamics(world, normalized_action)
            result["jepa_predictions"] = predictions
            if future_observation_mask is None:
                future_observation_mask = torch.ones(
                    world.shape[0], dtype=torch.bool, device=world.device
                )
            jepa = jepa_world_loss(
                predictions,
                targets,
                future_observation_mask,
                loss_type="mse",
            )
            losses["jepa"] = jepa["loss"]
            for name, value in jepa.items():
                if name != "loss":
                    losses[f"jepa_{name}"] = value
            total = (
                self.lambdas["jepa"] * jepa["loss"]
                if total is None
                else total + self.lambdas["jepa"] * jepa["loss"]
            )

        if progress_labels is not None and progress_output is not None:
            p_loss = progress_loss(
                progress_output,
                progress_labels,
                completion_targets=completion_targets,
            )
            losses["progress"] = p_loss["loss"]
            losses["progress_classification"] = p_loss["classification"]
            losses["progress_completion"] = p_loss["completion"]
            total = (
                self.lambdas["progress"] * p_loss["loss"]
                if total is None
                else total + self.lambdas["progress"] * p_loss["loss"]
            )

        result["losses"] = losses
        result["loss"] = total
        return result


def build_v2_policy(
    config: Any,
    *,
    backbone: SigLIP2Backbone | None = None,
    action_min: torch.Tensor | None = None,
    action_max: torch.Tensor | None = None,
    state_min: torch.Tensor | None = None,
    state_max: torch.Tensor | None = None,
    device: str | torch.device = "cpu",
    freeze_backbone: bool | None = None,
) -> RollJEPAV2Policy:
    """Build a V2 policy from a YAML/dict config.

    If ``backbone`` is supplied (tests, offline cached models), no SigLIP weights
    are loaded here.  Otherwise ``model.siglip.path`` must point to a local
    SigLIP 2 directory.  Action/state normalization bounds are read from
    ``dataset.norm_stats_path`` unless passed explicitly.
    """
    if backbone is None:
        path = _cfg_get(config, "model.siglip.path")
        if not path:
            raise ValueError("model.siglip.path is required when backbone is not provided")
        backbone = SigLIP2Backbone.from_pretrained(path, device=device)
    else:
        backbone = backbone.to(device=device)

    fusion_cfg = _cfg_get(config, "model.fusion", {}) or {}
    fusion = TaskGuidedFusionAdapter(
        vision_dim=int(_cfg_get(fusion_cfg, "vision_dim", backbone.vision_dim)),
        model_dim=int(_cfg_get(fusion_cfg, "model_dim", 384)),
        num_heads=int(_cfg_get(fusion_cfg, "num_heads", 8)),
        num_layers=int(_cfg_get(fusion_cfg, "num_layers", 2)),
        num_scene_layers=int(_cfg_get(fusion_cfg, "num_scene_layers", 2)),
        ffn_dim=_cfg_get(fusion_cfg, "ffn_dim", None),
        dropout=float(_cfg_get(fusion_cfg, "dropout", 0.0)),
    )
    semantic = PlanSemanticEncoder(
        text_dim=backbone.text_dim,
        model_dim=fusion.model_dim,
        dropout=float(_cfg_get(config, "model.semantic.dropout", 0.0)),
    )
    state_cfg = _cfg_get(config, "model.state", {}) or {}
    state_encoder = BimanualStateEncoder(
        per_arm_dim=int(_cfg_get(state_cfg, "per_arm_dim", 8)),
        embed_dim=int(_cfg_get(state_cfg, "embed_dim", 128)),
        hidden_dim=int(_cfg_get(state_cfg, "hidden_dim", 128)),
        dropout=float(_cfg_get(state_cfg, "dropout", 0.0)),
    )
    action_cfg = _cfg_get(config, "model.action", {}) or {}
    chunk_size = int(_cfg_get(action_cfg, "action_chunk_size", _cfg_get(config, "common.action_chunk_size", 32)))
    action_dim = int(_cfg_get(action_cfg, "action_dim", _cfg_get(config, "common.action_dim", 14)))
    history_cfg = _cfg_get(config, "model.action_history", {}) or {}
    previous_action_encoder = None
    if bool(history_cfg.get("enabled", False)):
        previous_action_encoder = PreviousActionEncoder(
            action_dim=action_dim,
            embed_dim=int(history_cfg.get("embed_dim", 128)),
            hidden_dim=int(history_cfg.get("hidden_dim", 128)),
            dropout=float(history_cfg.get("dropout", 0.0)),
        )
    history_dim = (
        previous_action_encoder.output_dim
        if previous_action_encoder is not None
        else 0
    )
    action_head = BimanualActionHead(
        input_dim=4 * fusion.model_dim + state_encoder.output_dim + history_dim,
        hidden_dims=tuple(_cfg_get(action_cfg, "hidden_dims", (1024, 1024, 1024, 1024))),
        action_chunk_size=chunk_size,
        action_dim=action_dim,
        dropout=float(_cfg_get(action_cfg, "dropout", 0.0)),
    )
    dynamics_cfg = _cfg_get(config, "model.dynamics", {}) or {}
    horizons = tuple(int(h) for h in (_cfg_get(dynamics_cfg, "horizons", (32,)) or (32,)))
    dynamics = DynamicsPredictor(
        world_dim=fusion.model_dim + state_encoder.output_dim,
        action_dim=action_dim,
        group_size=int(_cfg_get(dynamics_cfg, "group_size", 8)),
        horizons=horizons,
        action_embed_dim=int(_cfg_get(dynamics_cfg, "action_embed_dim", 384)),
        hidden_dim=int(_cfg_get(dynamics_cfg, "hidden_dim", 1024)),
        action_hidden_dim=int(_cfg_get(dynamics_cfg, "action_hidden_dim", 512)),
        dropout=float(_cfg_get(dynamics_cfg, "dropout", 0.0)),
    )
    progress_cfg = _cfg_get(config, "model.progress", {}) or {}
    progress_head = ProgressHead(
        input_dim=action_head.input_dim,
        hidden_dim=int(_cfg_get(progress_cfg, "hidden_dim", 256)),
        dropout=float(_cfg_get(progress_cfg, "dropout", 0.1)),
    )

    if action_min is None or action_max is None or state_min is None or state_max is None:
        stats_path = _cfg_get(config, "dataset.norm_stats_path")
        if not stats_path:
            raise ValueError(
                "Pass action/state bounds explicitly or set dataset.norm_stats_path"
            )
        bounds = load_robotwin_bounds(stats_path)
        action_min = bounds["action_min"] if action_min is None else action_min
        action_max = bounds["action_max"] if action_max is None else action_max
        state_min = bounds["state_min"] if state_min is None else state_min
        state_max = bounds["state_max"] if state_max is None else state_max

    lambdas = dict(_cfg_get(config, "training.lambdas", {}) or {})
    policy = RollJEPAV2Policy(
        backbone=backbone,
        semantic_encoder=semantic,
        fusion=fusion,
        state_encoder=state_encoder,
        previous_action_encoder=previous_action_encoder,
        action_head=action_head,
        dynamics=dynamics,
        progress_head=progress_head,
        action_min=action_min,
        action_max=action_max,
        state_min=state_min,
        state_max=state_max,
        action_chunk_size=chunk_size,
        action_dim=action_dim,
        use_proprio=bool(_cfg_get(config, "model.use_proprio", True)),
        semantic_mode=str(_cfg_get(config, "model.semantic.mode", "normal")),
        gripper_loss_weight=float(_cfg_get(config, "training.gripper_loss_weight", 0.2)),
        action_loss_type=str(_cfg_get(config, "training.action_loss", "l1")),
        use_action_mask=bool(_cfg_get(config, "training.use_action_mask", True)),
        lambdas=lambdas or None,
    )
    if freeze_backbone is not None:
        policy.backbone.set_vision_frozen(freeze_backbone)
        policy.backbone.set_text_frozen(freeze_backbone)
    else:
        freeze_vision = _cfg_get(config, "model.siglip.freeze_vision", None)
        freeze_text = _cfg_get(config, "model.siglip.freeze_text", None)
        if freeze_vision is not None:
            policy.backbone.set_vision_frozen(bool(freeze_vision))
        if freeze_text is not None:
            policy.backbone.set_text_frozen(bool(freeze_text))
    return policy.to(device)


def plan_semantic_inputs(
    plans: Sequence[TaskPlan],
    step_indices: Sequence[int],
    *,
    tokenizer: Any | None = None,
    max_length: int = 64,
) -> dict[str, Any]:
    """Prepare phrase strings, optional token tensors and field IDs for a batch."""
    if len(plans) != len(step_indices):
        raise ValueError("plans and step_indices must have the same length")
    phrases = []
    fields = []
    for plan, step_index in zip(plans, step_indices):
        step = plan.task_at(int(step_index))
        phrases.append(build_role_phrases(plan, int(step_index)))
        fields.append(field_ids_for_step(step))
    from .text import collate_field_ids

    output: dict[str, Any] = {
        "role_phrases": phrases,
        "field_ids": collate_field_ids(fields),
    }
    if tokenizer is not None:
        output.update(tokenize_role_phrases(tokenizer, phrases, max_length=max_length))
    return output


__all__ = [
    "DEFAULT_LAMBDAS",
    "RollJEPAV2Policy",
    "build_v2_policy",
    "load_robotwin_bounds",
    "plan_semantic_inputs",
]
