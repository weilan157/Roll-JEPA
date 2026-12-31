"""CPU tests for the P1-A multi-view and short-history fusion policies."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from models.policy import CNNBPTTPolicy

from experiments.qwen35_fusion.arch.multiview_policy import (
    CrossViewFusion,
    MULTIVIEW_CHECKPOINT_FORMAT,
    MULTIVIEW_VERSION,
    MultiViewPolicy,
    MultiViewTemporalPolicy,
    PROJECT_ROOT,
    TemporalFusion,
    TemporalPolicy,
    build_policy_from_base,
    load_multiview_checkpoint,
    save_multiview_checkpoint,
)
from experiments.qwen35_fusion.interface import (
    StructuredConditionEncoder,
    build_object_vocab,
)
from experiments.qwen35_fusion.tests.helpers import make_tiny_model, sample_conditions


ACTION_NATIVE_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints/libero90_qwen35_fusion/zeroshot_an_mlp/fusion_checkpoint.pt"
)
MODES = ("multiview", "temporal", "multi_temporal")
HISTORY_LEN = {"multiview": 1, "temporal": 3, "multi_temporal": 3}
NUM_CAMERAS = {"multiview": 2, "temporal": 1, "multi_temporal": 2}
TINY_FUSION_KWARGS = {"agent_hidden_dim": 32, "gate_hidden_dim": 8}
TINY_TEMPORAL_KWARGS = {"hidden_dim": 32, "gate_hidden_dim": 8}


def _uint8_pixels(
    *, batch: int = 2, history: int = 1, cameras: int = 2, image_size: int = 64,
    seed: int = 123,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (batch, history, cameras, 3, image_size, image_size),
        dtype=torch.uint8, generator=generator,
    )


def _make_bundle(tmp_path):
    config, model = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    encoder = StructuredConditionEncoder(
        model.embed_dim,
        object_vocab=build_object_vocab(conditions),
        max_steps=4,
        field_dim=8,
        step_dim=8,
        hidden_dim=24,
    )
    labels = {name: conditions[index] for index, name in enumerate(model.task_names)}
    return config, model, encoder, conditions, labels


def _build_policy(config, model, encoder, mode: str):
    return build_policy_from_base(
        config,
        model,
        encoder,
        mode,
        history_len=HISTORY_LEN[mode],
        fusion_kwargs=TINY_FUSION_KWARGS,
        temporal_fusion_kwargs=TINY_TEMPORAL_KWARGS,
    )


def _base_actions(model, encoder, features, state, conditions):
    task_embedding = encoder.forward_conditions(conditions, device=features.device)
    return model.predict_action(features, state, task_embedding=task_embedding)


def test_cross_view_fusion_identity_and_learning_signal():
    torch.manual_seed(0)
    fusion = CrossViewFusion()
    parameter_count = sum(p.numel() for p in fusion.parameters())
    assert 500_000 <= parameter_count <= 1_000_000, parameter_count

    wrist = torch.randn(3, 384)
    agent = torch.randn(3, 384)
    fused = fusion(wrist, agent)
    assert fused.shape == wrist.shape
    # Zero-initialized residual output: fused == wrist exactly at init.
    torch.testing.assert_close(fused, wrist)

    # Once the residual projection is nonzero, agentview changes the output and
    # receives gradients.
    with torch.no_grad():
        fusion.agent_out.weight.normal_(std=0.01)
        fusion.agent_out.bias.zero_()
    updated = fusion(wrist, agent)
    assert not torch.allclose(updated, wrist)
    perturbed_agent = agent + torch.linspace(-1.0, 1.0, steps=384)
    assert not torch.allclose(fusion(wrist, perturbed_agent), updated)
    agent_grad = perturbed_agent.detach().requires_grad_(True)
    fusion(wrist, agent_grad).sum().backward()
    assert agent_grad.grad is not None and agent_grad.grad.abs().sum() > 0

    # Optional LayerNorm variant matches the documented near-identity form.
    with_norm = CrossViewFusion(
        32, agent_hidden_dim=32, gate_hidden_dim=8, out_norm=True
    )
    wrist_32 = torch.randn(2, 32)
    agent_32 = torch.randn(2, 32)
    torch.testing.assert_close(
        with_norm(wrist_32, agent_32), F.layer_norm(wrist_32, (32,))
    )


def test_temporal_fusion_identity_and_history_dependence():
    torch.manual_seed(1)
    temporal = TemporalFusion()
    parameter_count = sum(p.numel() for p in temporal.parameters())
    assert 300_000 <= parameter_count <= 1_000_000, parameter_count

    history = torch.randn(2, 4, 384)
    fused = temporal(history)
    assert fused.shape == (2, 384)
    # Zero-initialized residual output: fused == current feature at init.
    torch.testing.assert_close(fused, history[:, -1])
    for length in (1, 2, 3, 4):
        assert temporal(history[:, :length]).shape == (2, 384)
    torch.testing.assert_close(temporal(history[:, :1]), history[:, 0])

    # Once the residual projection is nonzero, older frames affect the output.
    with torch.no_grad():
        temporal.context_proj.weight.normal_(std=0.02)
        temporal.context_proj.bias.zero_()
    updated = temporal(history)
    assert not torch.allclose(updated, history[:, -1])
    older_changed = history.clone()
    older_changed[:, 0] += torch.linspace(-1.0, 1.0, steps=384)
    assert not torch.allclose(temporal(older_changed), updated)

    with_norm = TemporalFusion(
        32, hidden_dim=16, gate_hidden_dim=8, out_norm=True
    )
    history_32 = torch.randn(2, 3, 32)
    torch.testing.assert_close(
        with_norm(history_32), F.layer_norm(history_32[:, -1], (32,))
    )
    torch.testing.assert_close(
        with_norm(history_32[:, :1]), F.layer_norm(history_32[:, 0], (32,))
    )


def test_multiview_policy_views_actions_and_base_reproduction(tmp_path):
    config, model, encoder, conditions, labels = _make_bundle(tmp_path)
    policy = _build_policy(config, model, encoder, "multiview")
    assert isinstance(policy, MultiViewPolicy)
    assert policy.mode == "multiview"
    assert policy.camera_names == ("robot0_eye_in_hand", "agentview")
    assert policy.history_len == 1
    assert policy.new_module_names == ("agentview_encoder", "fusion")
    assert policy.embed_dim == model.embed_dim
    policy.eval()

    # Agentview branch is initialized from the trained wrist visual encoder.
    for key, value in model.online_encoder.state_dict().items():
        torch.testing.assert_close(policy.agentview_encoder.state_dict()[key], value)
    probe = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(
            policy.agentview_encoder(probe), model.online_encoder(probe)
        )

    pixels = _uint8_pixels(batch=2, history=1, cameras=2)
    state = torch.randn(2, 7)
    batch_conditions = conditions[:2]
    with torch.no_grad():
        views = policy.encode_views(pixels)
        actions = policy.predict_action(pixels, state, batch_conditions)
    assert set(views) == {"features", "wrist", "agent"}
    for key in views:
        assert views[key].shape == (2, model.embed_dim)
    assert actions.shape == (2, model.action_chunk_size, 7)
    torch.testing.assert_close(views["features"], views["wrist"])
    with torch.no_grad():
        expected_wrist = model.online_encoder(
            model.normalize_pixel_values(pixels[:, -1])[:, 0]
        )
    torch.testing.assert_close(views["wrist"], expected_wrist)

    # 5-D fallback, forward(), denormalization and exact base reproduction at init.
    with torch.no_grad():
        actions_5d = policy.predict_action(pixels[:, 0], state, batch_conditions)
        base_actions = _base_actions(
            model, encoder, views["wrist"], state, batch_conditions
        )
        forward_actions = policy(pixels, state, batch_conditions)
    torch.testing.assert_close(actions_5d, actions)
    torch.testing.assert_close(actions, base_actions)
    torch.testing.assert_close(forward_actions, actions)
    denormalized = policy.denormalize_action(actions)
    assert denormalized.shape == actions.shape
    torch.testing.assert_close(denormalized, model.denormalize_action(actions))

    with torch.no_grad():
        training_output = policy.forward_for_training(
            pixels,
            state,
            batch_conditions,
            future_pixel_values=pixels,
            future_state=state,
            action_sequence=torch.zeros(2, model.action_chunk_size, 7),
        )
    assert training_output["action"].shape == (2, model.action_chunk_size, 7)
    assert training_output["next_action"].shape == training_output["action"].shape
    assert training_output["future_features"].shape == (2, model.embed_dim)
    assert training_output["future_features_prediction"].shape == (2, model.embed_dim)
    torch.testing.assert_close(training_output["next_action"], training_output["action"])


def test_temporal_policy_views_actions_and_history_lengths(tmp_path):
    config, model, encoder, conditions, labels = _make_bundle(tmp_path)
    policy = _build_policy(config, model, encoder, "temporal")
    assert isinstance(policy, TemporalPolicy)
    assert policy.mode == "temporal"
    assert policy.camera_names == ("robot0_eye_in_hand",)
    assert policy.history_len == 3
    assert policy.new_module_names == ("temporal_fusion",)
    policy.eval()

    pixels = _uint8_pixels(batch=2, history=3, cameras=1, seed=7)
    state = torch.randn(2, 7)
    batch_conditions = conditions[:2]
    with torch.no_grad():
        views = policy.encode_views(pixels)
        actions = policy.predict_action(pixels, state, batch_conditions)
        current = model.online_encoder(
            model.normalize_pixel_values(pixels[:, -1])[:, 0]
        )
    assert set(views) == {"features", "history"}
    assert views["history"].shape == (2, 3, model.embed_dim)
    assert views["features"].shape == (2, model.embed_dim)
    assert actions.shape == (2, model.action_chunk_size, 7)
    torch.testing.assert_close(views["history"][:, -1], current)
    torch.testing.assert_close(views["features"], current)

    # Partial histories are accepted (warm-up); a 5-D input is a one-frame history.
    with torch.no_grad():
        partial = policy.predict_action(pixels[:, -2:], state, batch_conditions)
        single = policy.predict_action(pixels[:, -1], state, batch_conditions)
        base_actions = _base_actions(model, encoder, current, state, batch_conditions)
    assert partial.shape == actions.shape
    assert single.shape == actions.shape
    torch.testing.assert_close(single, base_actions)

    with pytest.raises(ValueError, match="history"):
        policy.encode_views(_uint8_pixels(batch=2, history=4, cameras=1))


def test_multi_temporal_policy_combines_wrist_history_and_agentview(tmp_path):
    config, model, encoder, conditions, labels = _make_bundle(tmp_path)
    policy = _build_policy(config, model, encoder, "multi_temporal")
    assert isinstance(policy, MultiViewTemporalPolicy)
    assert policy.mode == "multi_temporal"
    assert policy.camera_names == ("robot0_eye_in_hand", "agentview")
    assert policy.history_len == 3
    assert policy.new_module_names == (
        "agentview_encoder", "fusion", "temporal_fusion"
    )
    policy.eval()

    pixels = _uint8_pixels(batch=2, history=3, cameras=2, seed=11)
    state = torch.randn(2, 7)
    batch_conditions = conditions[:2]
    with torch.no_grad():
        views = policy.encode_views(pixels)
        actions = policy.predict_action(pixels, state, batch_conditions)
        base_actions = _base_actions(
            model, encoder, views["history"][:, -1], state, batch_conditions
        )
    assert set(views) == {"features", "wrist", "agent", "history"}
    assert views["history"].shape == (2, 3, model.embed_dim)
    assert views["wrist"].shape == (2, model.embed_dim)
    assert views["agent"].shape == (2, model.embed_dim)
    assert views["features"].shape == (2, model.embed_dim)
    assert actions.shape == (2, model.action_chunk_size, 7)
    torch.testing.assert_close(views["wrist"], views["history"][:, -1])
    torch.testing.assert_close(views["features"], views["wrist"])
    torch.testing.assert_close(actions, base_actions)

    with torch.no_grad():
        fallback = policy.predict_action(pixels[:, -1], state, batch_conditions)
    assert fallback.shape == actions.shape


def test_new_modules_train_with_frozen_base_and_encoder(tmp_path):
    config, model, encoder, conditions, labels = _make_bundle(tmp_path)
    policy = _build_policy(config, model, encoder, "multiview")
    policy.eval()
    for parameter in list(model.parameters()) + list(encoder.parameters()):
        parameter.requires_grad_(False)
    assert all(p.requires_grad for p in policy.fusion.parameters())
    assert all(p.requires_grad for p in policy.agentview_encoder.parameters())

    pixels = _uint8_pixels(batch=2, history=1, cameras=2, seed=3)
    future_pixels = _uint8_pixels(batch=2, history=1, cameras=2, seed=4)
    state = torch.randn(2, 7)
    target = torch.zeros(2, model.action_chunk_size, 7)
    optimizer = torch.optim.SGD(policy.fusion.parameters(), lr=0.1)

    def training_loss():
        output = policy.forward_for_training(
            pixels,
            state,
            conditions[:2],
            future_pixel_values=future_pixels,
            future_state=state,
        )
        return F.mse_loss(output["action"], target) + F.mse_loss(
            output["next_action"], target
        )

    optimizer.zero_grad(set_to_none=True)
    training_loss().backward()
    # At init only the zero-initialized residual output gets a nonzero gradient.
    assert policy.fusion.agent_out.weight.grad is not None
    assert policy.fusion.agent_out.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters())
    assert all(p.grad is None for p in encoder.parameters())

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    agent_before = policy.agentview_encoder.adapter.query_tokens.detach().clone()
    training_loss().backward()
    # After the residual projection moves, gradients reach agentview and the gate.
    agent_grad = policy.agentview_encoder.adapter.query_tokens.grad
    assert agent_grad is not None and agent_grad.abs().sum() > 0
    gate_grad = policy.fusion.gate_mlp[0].weight.grad
    assert gate_grad is not None and gate_grad.abs().sum() > 0
    assert torch.equal(
        policy.agentview_encoder.adapter.query_tokens.detach(), agent_before
    )


@pytest.mark.parametrize("mode", MODES)
def test_multiview_checkpoint_roundtrip(tmp_path, mode):
    config, model, encoder, conditions, labels = _make_bundle(tmp_path)
    policy = _build_policy(config, model, encoder, mode)
    policy.eval()
    history_len = HISTORY_LEN[mode]
    pixels = _uint8_pixels(
        batch=2, history=history_len, cameras=NUM_CAMERAS[mode], seed=21
    )
    state = torch.randn(2, 7, generator=torch.Generator().manual_seed(22))
    batch_conditions = conditions[:2]
    with torch.no_grad():
        before_views = policy.encode_views(pixels)
        before_actions = policy.predict_action(pixels, state, batch_conditions)

    path = tmp_path / f"{mode}.pt"
    saved = save_multiview_checkpoint(
        path,
        policy,
        config,
        list(model.task_names),
        labels,
        mode,
        metadata={"mode": mode, "test": True},
    )
    assert saved == path and path.exists()

    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == MULTIVIEW_CHECKPOINT_FORMAT == "roll_jepa_multiview"
    assert payload["version"] == MULTIVIEW_VERSION == 1
    assert payload["mode"] == mode
    assert payload["base_config"]["model"]["vision_encoder"]["pretrained"] is False
    assert payload["base_task_names"] == list(model.task_names)
    assert payload["task_names"] == list(model.task_names)
    assert tuple(payload["camera_names"]) == policy.camera_names
    assert payload["history_len"] == history_len
    assert payload["metadata"] == {"mode": mode, "test": True}
    assert payload["encoder_config"] == encoder.config_dict()
    # Base state is strictly the base model: the extra modules are stored separately.
    base_keys = set(model.state_dict())
    assert set(payload["base_model_state_dict"]) == base_keys
    assert not any(
        key.startswith(("agentview_encoder.", "fusion.", "temporal_fusion."))
        for key in payload["base_model_state_dict"]
    )
    if mode == "temporal":
        assert payload["fusion_config"]["type"] == "TemporalFusion"
        assert "agentview_encoder_state_dict" not in payload
    else:
        assert payload["fusion_config"]["type"] == "CrossViewFusion"
        assert payload["agentview_encoder_state_dict"] is not None
    if mode == "multi_temporal":
        assert payload["temporal_fusion_config"]["type"] == "TemporalFusion"
        assert payload["temporal_fusion_state_dict"] is not None

    loaded_config, loaded_policy, loaded_labels, metadata = load_multiview_checkpoint(path)
    assert metadata == {"mode": mode, "test": True}
    assert loaded_labels == labels
    assert loaded_config.model.vision_encoder.pretrained is False
    assert type(loaded_policy) is type(policy)
    assert loaded_policy.mode == mode
    assert loaded_policy.camera_names == policy.camera_names
    assert loaded_policy.history_len == history_len
    assert loaded_policy.new_module_names == policy.new_module_names
    assert not loaded_policy.training
    for key, value in policy.base_model.state_dict().items():
        torch.testing.assert_close(loaded_policy.base_model.state_dict()[key], value)
    for key, value in policy.condition_encoder.state_dict().items():
        torch.testing.assert_close(
            loaded_policy.condition_encoder.state_dict()[key], value
        )
    if mode != "temporal":
        for key, value in policy.agentview_encoder.state_dict().items():
            torch.testing.assert_close(
                loaded_policy.agentview_encoder.state_dict()[key], value
            )

    with torch.no_grad():
        after_views = loaded_policy.encode_views(pixels)
        after_actions = loaded_policy.predict_action(pixels, state, batch_conditions)
    assert set(after_views) == set(before_views)
    for key in before_views:
        torch.testing.assert_close(after_views[key], before_views[key])
    torch.testing.assert_close(after_actions, before_actions)
    with torch.no_grad():
        fallback = loaded_policy.predict_action(pixels[:, -1], state, batch_conditions)
    assert fallback.shape == before_actions.shape


def test_relative_norm_stats_path_resolves_against_repo_root(tmp_path):
    config, model, encoder, conditions, labels = _make_bundle(tmp_path)
    policy = _build_policy(config, model, encoder, "temporal")
    policy.eval()
    checkpoint = tmp_path / "temporal.pt"
    save_multiview_checkpoint(
        checkpoint, policy, config, list(model.task_names), labels, "temporal"
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    stats_file = Path(config.dataset.norm_stats_path).resolve()
    relative = os.path.relpath(stats_file, PROJECT_ROOT)
    payload["base_config"]["dataset"]["norm_stats_path"] = relative
    relative_checkpoint = tmp_path / "temporal_relative.pt"
    torch.save(payload, relative_checkpoint)

    loaded_config, loaded_policy, loaded_labels, _ = load_multiview_checkpoint(
        relative_checkpoint
    )
    assert Path(loaded_config.dataset.norm_stats_path) == stats_file
    assert loaded_labels == labels
    pixels = _uint8_pixels(batch=1, history=3, cameras=1, seed=31)
    state = torch.randn(1, 7, generator=torch.Generator().manual_seed(32))
    with torch.no_grad():
        torch.testing.assert_close(
            loaded_policy.predict_action(pixels, state, conditions[:1]),
            policy.predict_action(pixels, state, conditions[:1]),
        )


def test_validation_and_mode_errors(tmp_path):
    config, model, encoder, conditions, labels = _make_bundle(tmp_path)
    with pytest.raises(ValueError, match="Unknown multi-view mode"):
        build_policy_from_base(config, model, encoder, "not_a_mode")
    with pytest.raises(ValueError, match="camera"):
        MultiViewPolicy(model, encoder, camera_names=("robot0_eye_in_hand",))
    with pytest.raises(ValueError, match="camera"):
        TemporalPolicy(
            model, encoder, camera_names=("robot0_eye_in_hand", "agentview")
        )
    wide_config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    wide_config.dataset.camera_names = ["robot0_eye_in_hand", "agentview"]
    wide_model = CNNBPTTPolicy(
        wide_config, list(model.task_names), wide_config.dataset.norm_stats_path
    )
    with pytest.raises(ValueError, match="wrist-only"):
        MultiViewPolicy(wide_model, encoder)

    policy = _build_policy(config, model, encoder, "multiview")
    with pytest.raises(ValueError, match="mode"):
        save_multiview_checkpoint(
            tmp_path / "wrong_mode.pt",
            policy,
            config,
            list(model.task_names),
            labels,
            "temporal",
        )
    with pytest.raises(KeyError, match="Missing condition labels"):
        save_multiview_checkpoint(
            tmp_path / "missing_labels.pt",
            policy,
            config,
            list(model.task_names),
            {"task_a": labels["task_a"]},
            "multiview",
        )
    with pytest.raises(ValueError, match="history"):
        policy.encode_views(_uint8_pixels(batch=2, history=2, cameras=2))
    with pytest.raises(ValueError, match="camera"):
        policy.encode_views(_uint8_pixels(batch=2, history=1, cameras=1))
    with pytest.raises(ValueError, match="condition"):
        policy.predict_action(
            _uint8_pixels(batch=2, history=1, cameras=2),
            torch.randn(2, 7),
            conditions[:1],
        )
    torch.save({"format": "something_else", "version": 1}, tmp_path / "wrong.pt")
    with pytest.raises(ValueError, match="Not a Roll-JEPA multi-view checkpoint"):
        load_multiview_checkpoint(tmp_path / "wrong.pt")


@pytest.mark.skipif(
    not ACTION_NATIVE_CHECKPOINT.exists(),
    reason="local action-native checkpoint not present",
)
def test_real_action_native_checkpoint_multiview_smoke():
    from experiments.qwen35_fusion.training import load_fusion_checkpoint

    config, model, encoder, labels, _ = load_fusion_checkpoint(ACTION_NATIVE_CHECKPOINT)
    policy = build_policy_from_base(config, model, encoder, "multiview")
    policy.eval()
    assert isinstance(policy, MultiViewPolicy)
    assert policy.embed_dim == 384
    assert policy.base_model.action_chunk_size == 16
    assert policy.camera_names == ("robot0_eye_in_hand", "agentview")
    assert 500_000 <= sum(p.numel() for p in policy.fusion.parameters()) <= 1_000_000

    condition = labels[list(model.task_names)[0]]
    generator = torch.Generator().manual_seed(0)
    pixels = torch.randint(
        0, 256, (1, 1, 2, 3, 224, 224), dtype=torch.uint8, generator=generator
    )
    state = torch.zeros(1, 7)
    with torch.no_grad():
        views = policy.encode_views(pixels)
        actions = policy.predict_action(pixels, state, [condition])
        base_actions = _base_actions(
            model, encoder, views["wrist"], state, [condition]
        )
    assert actions.shape == (1, 16, 7)
    assert torch.isfinite(actions).all()
    torch.testing.assert_close(actions, base_actions)
