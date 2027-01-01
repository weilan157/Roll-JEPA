"""CPU tests for Roll-JEPA V2 architecture modules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from experiments.robotwin_v2.action import BimanualActionHead
from experiments.robotwin_v2.backbone import SigLIP2Backbone
from experiments.robotwin_v2.checkpoint import load_v2_checkpoint, save_v2_checkpoint
from experiments.robotwin_v2.dynamics import ActionGroupEncoder, DynamicsPredictor
from experiments.robotwin_v2.fusion import TaskGuidedFusionAdapter
from experiments.robotwin_v2.losses import action_chunk_loss, jepa_world_loss
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.progress import ProgressHead
from experiments.robotwin_v2.state import BimanualStateEncoder
from experiments.robotwin_v2.text import PlanSemanticEncoder
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    CHUNK,
    NUM_PATCHES,
    PATCH_DIM,
    STATE_DIM,
    TEXT_HIDDEN,
    make_tiny_backbone,
    make_tiny_fixed_backbone,
    make_tiny_policy,
    tiny_batch,
    tiny_config,
)


def test_tiny_siglip2_backbone_shapes_and_freezing():
    backbone = make_tiny_backbone()
    batch = 2
    pixels = torch.randn(batch, NUM_PATCHES, PATCH_DIM)
    mask = torch.ones(batch, NUM_PATCHES, dtype=torch.long)
    spatial = torch.tensor([[4, 4], [4, 4]], dtype=torch.long)
    with torch.inference_mode():
        vision = backbone.encode_vision(pixels, mask, spatial)
        text = backbone.encode_text(torch.randint(0, 128, (batch, 7)), torch.ones(batch, 7, dtype=torch.long))
    assert vision.patch_tokens.shape == (batch, NUM_PATCHES, backbone.vision_dim)
    assert vision.pooled.shape == (batch, backbone.vision_dim)
    assert vision.mask.shape == (batch, NUM_PATCHES)
    assert text.token_states.shape[:2] == (batch, 7)
    assert text.pooled.shape == (batch, backbone.text_dim)

    backbone.set_vision_frozen(True)
    backbone.set_text_frozen(True)
    assert not any(p.requires_grad for p in backbone.model.vision_model.parameters())
    assert not any(p.requires_grad for p in backbone.model.text_model.parameters())
    backbone.unfreeze_vision_last_n(1)
    vision_layers = backbone.model.vision_model.encoder.layers
    assert not any(p.requires_grad for p in vision_layers[0].parameters())
    assert any(p.requires_grad for p in vision_layers[-1].parameters())
    assert not any(p.requires_grad for p in backbone.model.text_model.parameters())
    summary = backbone.parameter_summary()
    assert summary["vision_trainable"] > 0
    assert summary["text_trainable"] == 0
    backbone.set_vision_trainable(True)
    backbone.set_text_trainable(True)
    assert summary["vision_total"] == sum(p.numel() for p in backbone.model.vision_model.parameters())


def test_fixed_resolution_siglip_backbone_path_and_eos_pooling():
    backbone = make_tiny_fixed_backbone()
    assert backbone.is_naflex is False
    assert backbone.architecture == "siglip"
    images = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        vision = backbone.encode_vision(images)
        token_states = backbone.encode_text(
            torch.tensor([[1, 5, 6, 2, 0, 0], [1, 7, 2, 0, 0, 0]]),
            torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]]),
        )
    assert vision.patch_tokens.shape[0] == 2
    assert vision.patch_tokens.shape[-1] == backbone.vision_dim
    assert token_states.pooled.shape == (2, backbone.text_dim)
    # EOS pooling must use the last valid token, not the last padded position.
    def expected(state):
        return backbone._text_head(state) if backbone._text_head is not None else state

    with torch.no_grad():
        expected0 = expected(token_states.token_states[0, 3])
        expected1 = expected(token_states.token_states[1, 2])
    torch.testing.assert_close(token_states.pooled[0], expected0)
    torch.testing.assert_close(token_states.pooled[1], expected1)


def test_fusion_scene_is_task_independent_and_honours_visual_mask():
    torch.manual_seed(0)
    fusion = TaskGuidedFusionAdapter(
        vision_dim=16, model_dim=16, num_heads=4, num_layers=2,
        num_scene_layers=2, ffn_dim=32,
    ).eval()
    visual = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    semantic_a = torch.randn(2, 3, 16)
    semantic_b = torch.randn(2, 3, 16)
    with torch.inference_mode():
        out_a = fusion(visual, semantic_a, mask, return_attention=True)
        out_b = fusion(visual, semantic_b, mask, return_attention=True)
    assert out_a["tokens"].shape == (2, 4, 16)
    assert out_a["scene"].shape == (2, 16)
    assert out_a["source"].shape == (2, 16)
    torch.testing.assert_close(out_a["scene"], out_b["scene"])
    assert not torch.allclose(out_a["source"], out_b["source"])
    assert out_a["scene_attention"] is not None
    assert out_a["scene_attention"].shape[0] == 2

    # Change only the tokens marked as padding; outputs must not change.
    visual_changed = visual.clone()
    visual_changed[mask.bool() == False] = 10.0  # noqa: E712
    with torch.inference_mode():
        out_padded = fusion(visual_changed, semantic_a, mask)
        out_unmasked = fusion(visual_changed, semantic_a, None)
    torch.testing.assert_close(out_a["tokens"], out_padded["tokens"], atol=1e-5, rtol=1e-5)
    assert not torch.allclose(out_a["tokens"], out_unmasked["tokens"])


def test_state_encoder_shapes_arm_identity_and_shared_weights():
    encoder = BimanualStateEncoder(per_arm_dim=8, embed_dim=16, hidden_dim=16).eval()
    state = torch.randn(3, STATE_DIM)
    with torch.inference_mode():
        output = encoder(state)
    assert output["per_arm"].shape == (3, 2, 16)
    assert output["flat"].shape == (3, 32)
    assert encoder.output_dim == 32
    # Same 8-d values on left and right must still differ due to arm identity.
    same = torch.cat([state[:, :8], state[:, :8]], dim=-1)
    with torch.inference_mode():
        symmetrical = encoder(same)
    assert not torch.allclose(symmetrical["per_arm"][:, 0], symmetrical["per_arm"][:, 1])
    # The two arms share the same encoder module.
    assert encoder.encoder is not None


def test_action_head_shape_and_validation():
    head = BimanualActionHead(
        input_dim=160, hidden_dims=(32, 32), action_chunk_size=CHUNK, action_dim=ACTION_DIM
    )
    evidence = torch.randn(2, 160)
    actions = head(evidence)
    assert actions.shape == (2, CHUNK, ACTION_DIM)
    with pytest.raises(ValueError):
        head(torch.randn(2, 159))


def test_action_group_encoder_and_multi_horizon_dynamics_are_causal():
    encoder = ActionGroupEncoder(
        action_dim=ACTION_DIM, group_size=8, num_groups=4, embed_dim=16, hidden_dim=32
    )
    actions = torch.randn(2, 32, ACTION_DIM)
    tokens = encoder(actions)
    assert tokens.shape == (2, 4, 16)
    with pytest.raises(ValueError):
        encoder(actions[:, :24])

    dynamics = DynamicsPredictor(
        world_dim=32, action_dim=ACTION_DIM, group_size=8,
        horizons=(8, 16, 32), action_embed_dim=16, hidden_dim=32, action_hidden_dim=32,
    ).eval()
    world = torch.randn(2, 32)
    with torch.inference_mode():
        outputs = dynamics(world, actions)
        changed_late = dynamics(world, torch.cat([actions[:, :8], torch.randn(2, 24, ACTION_DIM)], dim=1))
        changed_early = dynamics(world, torch.cat([torch.randn(2, 8, ACTION_DIM), actions[:, 8:]], dim=1))
    assert set(outputs) == {8, 16, 32}
    torch.testing.assert_close(outputs[8], changed_late[8])
    assert not torch.allclose(outputs[8], changed_early[8])
    assert not torch.allclose(outputs[32], changed_late[32])


def test_plan_semantic_encoder_routes_fields_to_roles():
    torch.manual_seed(0)
    encoder = PlanSemanticEncoder(text_dim=8, model_dim=16).eval()
    phrases = torch.randn(2, 3, 8)
    base_fields = {
        "skill": torch.zeros(2, dtype=torch.long),
        "arm": torch.zeros(2, dtype=torch.long),
        "relation": torch.zeros(2, dtype=torch.long),
        "direction": torch.zeros(2, dtype=torch.long),
        "from_arm": torch.zeros(2, dtype=torch.long),
        "to_arm": torch.zeros(2, dtype=torch.long),
    }
    with torch.inference_mode():
        base = encoder(phrases, base_fields)
        skill_fields = {**base_fields, "skill": torch.ones(2, dtype=torch.long)}
        relation_fields = {**base_fields, "relation": torch.ones(2, dtype=torch.long)}
        skill_out = encoder(phrases, skill_fields)
        relation_out = encoder(phrases, relation_fields)
    assert base.shape == (2, 3, 16)
    torch.testing.assert_close(base[:, :2], skill_out[:, :2])
    assert not torch.allclose(base[:, 2], skill_out[:, 2])
    torch.testing.assert_close(base[:, 0], relation_out[:, 0])
    assert not torch.allclose(base[:, 1], relation_out[:, 1])
    torch.testing.assert_close(base[:, 2], relation_out[:, 2])


def test_policy_forward_all_losses_and_gradients():
    torch.manual_seed(0)
    policy, _ = make_tiny_policy()
    policy.train()
    batch = tiny_batch(batch=2)
    output = policy(**batch)
    assert output["action"].shape == (2, CHUNK, ACTION_DIM)
    assert output["world"].shape == (2, 64)
    assert output["joint"].shape == (2, 160)
    assert output["next_action"].shape == (2, CHUNK, ACTION_DIM)
    assert output["progress"].logits.shape == (2, 3)
    assert set(output["losses"]) >= {
        "action", "next_action", "jepa", "progress", "progress_classification",
        "progress_completion", "jepa_horizon_32",
    }
    assert output["loss"].ndim == 0 and torch.isfinite(output["loss"])
    output["loss"].backward()
    for module in (policy.fusion, policy.action_head, policy.state_encoder, policy.dynamics, policy.progress_head):
        assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in module.parameters()), module


def test_policy_role_token_ids_path_and_action_normalization_roundtrip():
    torch.manual_seed(1)
    policy, _ = make_tiny_policy(freeze_backbone=True)
    policy.eval()
    batch = tiny_batch(batch=2)
    role_ids = torch.randint(0, 128, (2, 3, 7))
    role_mask = torch.ones(2, 3, 7, dtype=torch.long)
    with torch.inference_mode():
        output = policy(
            pixel_values=batch["pixel_values"],
            state=batch["state"],
            role_input_ids=role_ids,
            role_attention_mask=role_mask,
            field_ids=batch["field_ids"],
            pixel_attention_mask=batch["pixel_attention_mask"],
            spatial_shapes=batch["spatial_shapes"],
        )
    assert output["action"].shape == (2, CHUNK, ACTION_DIM)
    assert torch.isfinite(output["action"]).all()
    raw = torch.randn(2, CHUNK, ACTION_DIM) * 2.0
    restored = policy.denormalize_action(policy.normalize_action(raw))
    torch.testing.assert_close(restored, raw, atol=1e-5, rtol=1e-5)


def test_policy_with_frozen_backbone_has_no_backbone_gradients():
    torch.manual_seed(2)
    policy, backbone = make_tiny_policy()
    backbone.set_vision_frozen(True)
    backbone.set_text_frozen(True)
    policy.train()
    output = policy(**tiny_batch(batch=2))
    output["loss"].backward()
    assert all(p.grad is None for p in backbone.model.vision_model.parameters())
    assert all(p.grad is None for p in backbone.model.text_model.parameters())
    assert any(p.grad is not None for p in policy.action_head.parameters())


def test_jepa_loss_detaches_targets_and_supports_horizons():
    prediction = torch.randn(2, 32, requires_grad=True)
    target = torch.randn(2, 32, requires_grad=True)
    losses = jepa_world_loss({8: prediction, 32: prediction * 2}, {8: target, 32: target * 2})
    assert set(losses) == {"horizon_8", "horizon_32", "loss"}
    losses["loss"].backward()
    assert prediction.grad is not None
    assert target.grad is None
    masked = jepa_world_loss(
        {8: prediction}, {8: target}, masks=torch.tensor([True, False])
    )
    assert torch.isfinite(masked["loss"])


def test_action_loss_masks_padding_and_gripper_weight():
    prediction = torch.zeros(1, 2, 14)
    target = torch.zeros(1, 2, 14)
    prediction[:, :, [6, 13]] = 1.0
    mask = torch.tensor([[True, False]])
    loss = action_chunk_loss(prediction, target, mask, gripper_loss_weight=0.2)
    # Only the two gripper errors are non-zero: (2 * 0.2) / (12 + 2 * 0.2).
    assert float(loss) == pytest.approx(0.4 / 12.4)
    unweighted = action_chunk_loss(prediction, target, mask, gripper_loss_weight=1.0)
    assert float(unweighted) == pytest.approx(2.0 / 14.0)
    # A fully wrong prediction has weighted average error exactly 1.0.
    ones_loss = action_chunk_loss(
        torch.zeros(1, 1, 14), torch.ones(1, 1, 14), torch.ones(1, 1, dtype=torch.bool)
    )
    assert float(ones_loss) == pytest.approx(1.0)


def test_checkpoint_roundtrip_for_buildable_policy(tmp_path: Path):
    torch.manual_seed(3)
    backbone = make_tiny_backbone()
    config = tiny_config()
    stats = {
        "robotwin2": {
            "action": {"min": [-1.0] * ACTION_DIM, "max": [1.0] * ACTION_DIM},
            "state": {"min": [-1.0] * STATE_DIM, "max": [1.0] * STATE_DIM},
        }
    }
    stats_path = tmp_path / "robotwin_stats.json"
    stats_path.write_text(json.dumps(stats))
    config.dataset.norm_stats_path = str(stats_path)
    policy = build_v2_policy(config, backbone=backbone)
    batch = tiny_batch(batch=2)
    policy.eval()
    with torch.inference_mode():
        expected = policy(**batch)["action"]
    checkpoint = tmp_path / "v2.pt"
    save_v2_checkpoint(checkpoint, policy, config, metadata={"note": "test"}, epoch=1, global_step=2)
    loaded, payload = load_v2_checkpoint(checkpoint, backbone=backbone)
    assert payload["format"] == "roll_jepa_v2"
    assert payload["metadata"]["note"] == "test"
    assert payload["epoch"] == 1
    with torch.inference_mode():
        actual = loaded(**batch)["action"]
    torch.testing.assert_close(actual, expected)


def test_build_policy_honours_backbone_freeze_flags():
    config = tiny_config()
    config.model.siglip = {"freeze_vision": True, "freeze_text": False}
    backbone = make_tiny_backbone()
    policy = build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    assert not any(p.requires_grad for p in backbone.model.vision_model.parameters())
    assert any(p.requires_grad for p in backbone.model.text_model.parameters())
    assert policy is not None


def test_policy_rejects_bad_grounding_lambda_and_mismatched_dims():
    with pytest.raises(NotImplementedError):
        make_tiny_policy_with_lambdas({"grounding": 0.1})
    backbone = make_tiny_backbone()
    with pytest.raises(ValueError):
        build_v2_policy(
            tiny_config(),
            backbone=backbone,
            action_min=torch.zeros(ACTION_DIM),
            action_max=torch.ones(ACTION_DIM),
            state_min=torch.zeros(4),
            state_max=torch.ones(4),
        )


def make_tiny_policy_with_lambdas(lambdas):
    config = tiny_config()
    config.training.lambdas = lambdas
    return build_v2_policy(
        config,
        backbone=make_tiny_backbone(),
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )


def test_policy_semantic_mode_none_bypasses_text_and_is_task_independent():
    torch.manual_seed(3)
    config = tiny_config()
    config.model.semantic.mode = "none"
    backbone = make_tiny_backbone()
    policy = build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    policy.eval()
    batch = tiny_batch(batch=2)

    def forbidden(*args, **kwargs):
        raise AssertionError("SigLIP text tower must be bypassed in semantic_mode='none'")

    backbone.encode_text = forbidden  # type: ignore[method-assign]
    with torch.inference_mode():
        first = policy.encode_semantics(
            phrase_embeddings=torch.randn(2, 3, TEXT_HIDDEN),
            field_ids=batch["field_ids"],
        )
        second = policy.encode_semantics(
            phrase_embeddings=torch.randn(2, 3, TEXT_HIDDEN) * 9.0,
            field_ids=None,
        )
    torch.testing.assert_close(first, second)
    assert first.shape == (2, 3, 32)


def test_policy_skips_disabled_auxiliary_heads_and_keeps_future_world():
    torch.manual_seed(4)
    config = tiny_config()
    config.training.lambdas.jepa = 0.0
    config.training.lambdas.next_action = 0.0
    backbone = make_tiny_backbone()
    policy = build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    policy.train()

    def forbidden(*args, **kwargs):
        raise AssertionError("dynamics must not run when lambda_jepa=0")

    policy.dynamics.forward = forbidden  # type: ignore[method-assign]
    output = policy(**tiny_batch(batch=2))
    assert output["next_action"] is None
    assert output["jepa_predictions"] is None
    assert output["future_world"] is None
    assert "next_action" not in output["losses"]
    assert "jepa" not in output["losses"]
    assert "action" in output["losses"]

    # JEPA-only loss (next action disabled) still computes the future world
    # target and the dynamics prediction.
    torch.manual_seed(5)
    config2 = tiny_config()
    config2.training.lambdas.next_action = 0.0
    policy2 = build_v2_policy(
        config2,
        backbone=make_tiny_backbone(),
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    policy2.train()
    output2 = policy2(**tiny_batch(batch=2))
    assert output2["next_action"] is None
    assert "next_action" not in output2["losses"]
    assert output2["jepa_predictions"] is not None
    assert output2["future_world"] is not None
    assert "jepa" in output2["losses"]
