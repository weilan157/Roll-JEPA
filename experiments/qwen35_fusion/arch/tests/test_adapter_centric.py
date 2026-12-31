"""CPU tests for the adapter-centric architecture and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from experiments.qwen35_fusion.arch.adapter_centric import (
    ADAPTER_CENTRIC_CHECKPOINT_FORMAT,
    AdapterCentricPolicy,
    ConditionedVisualAdapter,
    StableActionAdapter,
    StableActionResidual,
    build_adapter_centric_policy,
    load_adapter_centric_checkpoint,
    save_adapter_centric_checkpoint,
    select_adapter_centric_parameters,
)
from experiments.qwen35_fusion.interface import (
    StructuredConditionEncoder,
    build_object_vocab,
)
from experiments.qwen35_fusion.fusion_policy import QwenFusionPolicy
from experiments.qwen35_fusion.tests.helpers import (
    make_tiny_model,
    sample_conditions,
)

WRIST_CAMERA = "robot0_eye_in_hand"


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
    ).eval()
    labels = {name: conditions[index] for index, name in enumerate(model.task_names)}
    return config, model, encoder, conditions, labels


def _uint8_pixels(
    *, batch: int = 2, history: int = 1, cameras: int = 1, image_size: int = 64,
    seed: int = 123,
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (batch, history, cameras, 3, image_size, image_size),
        dtype=torch.uint8, generator=generator,
    )


def _condition_embedding(encoder, conditions, device="cpu"):
    return encoder.forward_conditions(conditions, device=device)


# ---------------------------------------------------------------------------
# Architecture / initialization invariants
# ---------------------------------------------------------------------------


def test_conditioned_adapter_exactly_matches_base_at_init(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        None, model, encoder,
        adapter_mode="conditioned", action_mode="residual",
        adapter_kwargs={"condition_dim": model.embed_dim, "max_position_tokens": 49},
        residual_kwargs={"input_dim": model.action_mlp_input_dim},
    ).eval()

    pixels = _uint8_pixels(batch=2)
    frame = AdapterCentricPolicy._current_frame(pixels)
    normalized = model.normalize_pixel_values(frame.unsqueeze(1))[:, 0]
    tokens = model.online_encoder._layer4_tokens(normalized)
    with torch.no_grad():
        base_out = model.online_encoder.adapter(tokens).squeeze(1)
        cond = _condition_embedding(encoder, conditions[:2])
        cva_out = policy.visual_adapter(tokens, condition=cond)
    torch.testing.assert_close(cva_out, base_out, atol=1e-6, rtol=1e-5)

    # The full policy must also match the untouched QwenFusionPolicy at init.
    state = torch.zeros(2, 7)
    with torch.no_grad():
        new_action = policy.predict_action(pixels, state, conditions[:2])
        base_action = QwenFusionPolicy(model, encoder).predict_action(
            pixels[:, 0], state, conditions[:2]
        )
    torch.testing.assert_close(new_action, base_action, atol=1e-6, rtol=1e-5)


def test_conditioned_adapter_uses_condition_and_positions(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    adapter = ConditionedVisualAdapter.from_base(
        model.online_encoder.adapter, condition_dim=model.embed_dim
    ).eval()
    tokens = torch.randn(3, 49, adapter.feature_dim)
    with torch.no_grad():
        reset = adapter(tokens, condition=torch.randn(3, model.embed_dim))
        adapter.condition_query.weight.normal_(std=0.1)
        adapter.condition_film[-1].weight.normal_(std=0.1)
        adapter.position_embedding.normal_(std=0.1)
        generator = torch.Generator().manual_seed(7)
        cond_a = torch.randn(3, model.embed_dim, generator=generator)
        cond_b = torch.randn(3, model.embed_dim, generator=generator)
        out_a = adapter(tokens, condition=cond_a)
        out_b = adapter(tokens, condition=cond_b)
        out_none = adapter(tokens, condition=None)
    assert torch.isfinite(out_a).all()
    assert not torch.allclose(out_a, out_b, atol=1e-5)
    assert not torch.allclose(out_a, reset, atol=1e-5)
    assert not torch.allclose(out_none, reset, atol=1e-5)
    # A zero condition at initialization is the base output; a trained position
    # embedding still changes the output even without a condition.
    assert out_none.shape == (3, model.embed_dim)


def test_stable_residual_zero_init_and_output_shape(tmp_path):
    _, model, encoder, _, _ = _make_bundle(tmp_path)
    residual = StableActionResidual(
        input_dim=model.action_mlp_input_dim,
        action_dim=model.action_chunk_size * model.action_dim,
    ).eval()
    mlp_input = torch.randn(4, model.action_mlp_input_dim)
    with torch.no_grad():
        assert torch.count_nonzero(residual(mlp_input)) == 0
        delta = residual(mlp_input)
    assert delta.shape == (4, model.action_chunk_size * model.action_dim)
    # Changing only the gate scales the residual linearly without changing shape.
    with torch.no_grad():
        residual.fc3.weight.normal_(std=0.05)
        residual.fc3.bias.normal_(std=0.05)
        residual.gate.fill_(0.5)
        half = residual(mlp_input)
        residual.gate.fill_(1.0)
        full = residual(mlp_input)
    torch.testing.assert_close(half * 2.0, full, atol=1e-6, rtol=1e-5)


def test_lowrank_action_adapter_exactly_matches_base_at_init(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        None, model, encoder, adapter_mode="base", action_mode="lowrank",
        action_adapter_kwargs={"rank": 8},
    ).eval()
    pixels = _uint8_pixels(batch=2)
    state = torch.zeros(2, 7)
    with torch.no_grad():
        new_action = policy.predict_action(pixels, state, conditions[:2])
        base_action = QwenFusionPolicy(model, encoder).predict_action(
            pixels[:, 0], state, conditions[:2]
        )
        hidden = torch.randn(2, model.action_output.in_features)
        adapted_hidden, delta = policy.action_adapter(hidden)
    torch.testing.assert_close(new_action, base_action, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(adapted_hidden, hidden, atol=0.0, rtol=0.0)
    assert torch.count_nonzero(delta) == 0
    assert policy.action_adapter.hidden_up.weight.abs().sum() == 0
    assert policy.action_adapter.out_up.weight.abs().sum() == 0

    # After perturbing the low-rank branches, the output shape stays intact.
    with torch.no_grad():
        policy.action_adapter.hidden_up.weight.normal_(std=0.02)
        policy.action_adapter.out_up.weight.normal_(std=0.02)
        out = policy.predict_action(pixels, state, conditions[:2])
    assert out.shape == new_action.shape
    assert not torch.allclose(out, new_action, atol=1e-6)


def test_lowrank_gradient_flow_and_trainable_groups(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        None, model, encoder, adapter_mode="base", action_mode="lowrank",
        action_adapter_kwargs={"rank": 8},
    )
    groups = select_adapter_centric_parameters(policy)
    assert set(groups) == {"interface", "adapter", "lowrank"}
    assert policy.base_model.action_mlp[1].weight.requires_grad is False
    assert policy.action_adapter.hidden_up.weight.requires_grad is True
    trainable = [p for params in groups.values() for p in params]
    policy.train()
    policy.base_model.online_encoder.backbone.eval()
    pixels = _uint8_pixels(batch=2)
    state = torch.zeros(2, 7)
    actions = torch.zeros(2, model.action_chunk_size, model.action_dim)
    output = policy.forward_for_training(
        pixels, state, conditions[:2],
        future_pixel_values=pixels, future_state=state, action_sequence=actions,
    )
    loss = output["action"].pow(2).mean() + output["next_action"].pow(2).mean()
    loss.backward()
    assert policy.action_adapter.hidden_up.weight.grad is not None
    assert policy.action_adapter.hidden_down.weight.grad is not None
    assert policy.action_adapter.out_up.weight.grad is not None
    assert policy.action_adapter.out_down.weight.grad is not None
    assert all(p.grad is None for p in policy.base_model.online_encoder.backbone.parameters())
    assert policy.base_model.action_mlp[1].weight.grad is None
    assert all(p.grad is not None for p in trainable)


def test_trainable_groups_follow_responsibility_split(tmp_path):
    config, model, encoder, _, _ = _make_bundle(tmp_path)
    frozen = build_adapter_centric_policy(
        config, model, encoder, adapter_mode="conditioned", action_mode="frozen",
        adapter_kwargs={"condition_dim": model.embed_dim},
    )
    groups = select_adapter_centric_parameters(frozen)
    assert set(groups) == {"interface", "adapter"}
    assert frozen.base_model.online_encoder.backbone.conv1.weight.requires_grad is False
    assert frozen.base_model.action_mlp[1].weight.requires_grad is False
    assert frozen.visual_adapter.feature_proj.weight.requires_grad is True
    assert frozen.visual_adapter.condition_film[-1].weight.requires_grad is True

    full = build_adapter_centric_policy(
        config, model, encoder, adapter_mode="base", action_mode="full",
    )
    groups_full = select_adapter_centric_parameters(full)
    assert set(groups_full) == {"interface", "adapter", "action"}
    assert full.base_model.online_encoder.adapter.feature_proj.weight.requires_grad is True
    assert full.base_model.action_mlp[1].weight.requires_grad is True
    assert full.base_model.future_feature_mlp[1].weight.requires_grad is False
    assert full.base_model.task_projection.weight.requires_grad is False

    residual = build_adapter_centric_policy(
        config, model, encoder, adapter_mode="conditioned", action_mode="residual",
        adapter_kwargs={"condition_dim": model.embed_dim},
    )
    groups_residual = select_adapter_centric_parameters(residual)
    assert set(groups_residual) == {"interface", "adapter", "residual"}
    assert residual.base_model.action_mlp[1].weight.requires_grad is False
    assert residual.action_residual.fc3.weight.requires_grad is True
    # No parameter may be duplicated across optimizer groups.
    all_ids = [id(p) for params in groups_residual.values() for p in params]
    assert len(all_ids) == len(set(all_ids))
    for parameter in residual.base_model.online_encoder.backbone.parameters():
        assert parameter.requires_grad is False


def test_training_forward_and_gradient_flow(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        None, model, encoder, adapter_mode="conditioned", action_mode="residual",
        adapter_kwargs={"condition_dim": model.embed_dim},
    )
    groups = select_adapter_centric_parameters(policy)
    trainable = [p for params in groups.values() for p in params]
    policy.train()
    policy.base_model.online_encoder.backbone.eval()
    pixels = _uint8_pixels(batch=2)
    state = torch.zeros(2, 7)
    actions = torch.zeros(2, model.action_chunk_size, model.action_dim)
    output = policy.forward_for_training(
        pixels, state, conditions[:2],
        future_pixel_values=pixels, future_state=state, action_sequence=actions,
    )
    assert output["action"].shape == (2, model.action_chunk_size, model.action_dim)
    assert output["next_action"].shape == output["action"].shape
    assert output["future_features"].shape == (2, model.embed_dim)
    assert output["future_features_prediction"].shape == (2, model.embed_dim)
    loss = (
        output["action"].pow(2).mean()
        + output["next_action"].pow(2).mean()
        + output["future_features_prediction"].pow(2).mean()
    )
    loss.backward()
    assert policy.visual_adapter.condition_film[-1].weight.grad is not None
    assert policy.visual_adapter.condition_query.weight.grad is not None
    assert policy.visual_adapter.position_embedding.grad is not None
    assert policy.visual_adapter.feature_proj.weight.grad is not None
    assert policy.condition_encoder.output[-1].weight.grad is not None
    assert policy.action_residual.fc1.weight.grad is not None
    assert policy.action_residual.fc3.weight.grad is not None
    assert all(p.grad is None for p in policy.base_model.online_encoder.backbone.parameters())
    assert policy.base_model.action_mlp[1].weight.grad is None
    assert all(p.grad is not None for p in trainable)


def test_pixel_layouts_are_equivalent(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        None, model, encoder, adapter_mode="conditioned", action_mode="residual",
        adapter_kwargs={"condition_dim": model.embed_dim},
    ).eval()
    pixels = _uint8_pixels(batch=2)
    state = torch.zeros(2, 7)
    with torch.no_grad():
        out_6d = policy.predict_action(pixels, state, conditions[:2])
        out_5d = policy.predict_action(pixels[:, 0], state, conditions[:2])
        out_4d = policy.predict_action(pixels[:, 0, 0], state, conditions[:2])
        out_last = policy.predict_action(
            torch.cat([pixels, pixels], dim=1), state, conditions[:2]
        )
    torch.testing.assert_close(out_6d, out_5d, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(out_6d, out_4d, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(out_6d, out_last, atol=1e-6, rtol=1e-5)


def test_policy_validates_shapes(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        None, model, encoder, adapter_mode="conditioned", action_mode="residual",
        adapter_kwargs={"condition_dim": model.embed_dim},
    ).eval()
    with pytest.raises(ValueError):
        policy.predict_action(_uint8_pixels(cameras=2), torch.zeros(2, 7), conditions[:2])
    with pytest.raises(ValueError):
        policy.predict_action(_uint8_pixels(history=2, cameras=2), torch.zeros(2, 7), conditions[:2])
    with pytest.raises(ValueError):
        policy.encode_visual(_uint8_pixels(), task_embedding=None)
    with pytest.raises(ValueError):
        policy.visual_adapter(torch.randn(2, 50, policy.visual_adapter.feature_dim),
                              condition=torch.randn(2, model.embed_dim))
    with pytest.raises(ValueError):
        AdapterCentricPolicy(
            model, encoder, adapter_mode="conditioned", action_mode="frozen"
        )


def test_conditioned_adapter_component_flags(tmp_path):
    _, model, _, _, _ = _make_bundle(tmp_path)
    base_adapter = model.online_encoder.adapter
    tokens = torch.randn(3, 49, base_adapter.feature_proj.in_features)
    with torch.no_grad():
        base_out = base_adapter(tokens).squeeze(1)
        cond_a = torch.randn(3, 16, generator=torch.Generator().manual_seed(1))
        cond_b = torch.randn(3, 16, generator=torch.Generator().manual_seed(2))

    cases = [
        (False, False, False, 0),
        (True, False, False, 49 * 16),
        (False, True, False, 2 * 16 + 16 * 256 + 256 + 256 * 32 + 32),
        (False, False, True, 2 * 16 + 16 * 16 + 16),
        (True, True, True, None),
    ]
    for use_position, use_film, use_query, new_param_count in cases:
        adapter = ConditionedVisualAdapter.from_base(
            base_adapter,
            condition_dim=16,
            use_position=use_position,
            use_film=use_film,
            use_query=use_query,
        ).eval()
        with torch.no_grad():
            out = adapter(tokens, condition=cond_a)
            torch.testing.assert_close(out, base_out, atol=1e-6, rtol=1e-5)
            if not (use_film or use_query):
                # Without condition pathways, the condition has no effect.
                torch.testing.assert_close(
                    adapter(tokens, condition=cond_b), out, atol=0.0, rtol=0.0
                )
        if new_param_count is not None:
            base_params = sum(p.numel() for p in base_adapter.parameters())
            assert sum(p.numel() for p in adapter.parameters()) == base_params + new_param_count
        if use_position and not use_film and not use_query:
            with torch.no_grad():
                adapter.position_embedding.normal_(std=0.05)
                assert not torch.allclose(adapter(tokens, condition=cond_a), out, atol=1e-5)
        if use_film and not use_position and not use_query:
            with torch.no_grad():
                adapter.condition_film[-1].weight.normal_(std=0.05)
                a = adapter(tokens, condition=cond_a)
                b = adapter(tokens, condition=cond_b)
                assert not torch.allclose(a, b, atol=1e-5)
        if use_query and not use_position and not use_film:
            with torch.no_grad():
                adapter.condition_query.weight.normal_(std=0.05)
                a = adapter(tokens, condition=cond_a)
                b = adapter(tokens, condition=cond_b)
                assert not torch.allclose(a, b, atol=1e-5)


def test_lowrank_action_adapter_component_flags(tmp_path):
    _, model, encoder, conditions, _ = _make_bundle(tmp_path)
    pixels = _uint8_pixels(batch=2)
    state = torch.zeros(2, 7)
    hidden = torch.randn(2, model.action_output.in_features)
    counts = {}
    for use_hidden, use_output in ((True, False), (False, True), (True, True)):
        policy = build_adapter_centric_policy(
            None, model, encoder, adapter_mode="base", action_mode="lowrank",
            action_adapter_kwargs={"rank": 32, "use_hidden": use_hidden, "use_output": use_output},
        ).eval()
        adapter = policy.action_adapter
        counts[(use_hidden, use_output)] = sum(p.numel() for p in adapter.parameters())
        assert (adapter.hidden_down is not None) is use_hidden
        assert (adapter.out_down is not None) is use_output
        with torch.no_grad():
            action = policy.predict_action(pixels, state, conditions[:2])
            base = QwenFusionPolicy(model, encoder).predict_action(
                pixels[:, 0], state, conditions[:2]
            )
            adapted, delta = adapter(hidden)
            torch.testing.assert_close(action, base, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(adapted, hidden, atol=0.0, rtol=0.0)
            assert torch.count_nonzero(delta) == 0
            if use_hidden:
                adapter.hidden_up.weight.normal_(std=0.02)
            if use_output:
                adapter.out_up.weight.normal_(std=0.02)
            new_action = policy.predict_action(pixels, state, conditions[:2])
            adapted2, delta2 = adapter(hidden)
            assert not torch.allclose(new_action, base, atol=1e-6)
            if use_output:
                assert not torch.equal(delta2, torch.zeros_like(delta2))
            else:
                assert torch.count_nonzero(delta2) == 0
            if use_hidden:
                assert not torch.allclose(adapted2, hidden, atol=1e-6)
            else:
                torch.testing.assert_close(adapted2, hidden, atol=0.0, rtol=0.0)
    assert counts[(True, True)] == counts[(True, False)] + counts[(False, True)] - 1
    with pytest.raises(ValueError):
        build_adapter_centric_policy(
            None, model, encoder, adapter_mode="base", action_mode="lowrank",
            action_adapter_kwargs={"rank": 32, "use_hidden": False, "use_output": False},
        )


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "adapter_mode,action_mode",
    [("base", "full"), ("base", "residual"), ("base", "lowrank"), ("conditioned", "residual")],
)
def test_checkpoint_roundtrip(tmp_path, adapter_mode, action_mode):
    config, model, encoder, _, labels = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        config, model, encoder,
        adapter_mode=adapter_mode,
        action_mode=action_mode,
        adapter_kwargs={"condition_dim": model.embed_dim} if adapter_mode == "conditioned" else None,
        residual_kwargs={"input_dim": model.action_mlp_input_dim} if action_mode == "residual" else None,
    ).eval()
    # Move away from the zero-initialized point so the roundtrip tests actual weights.
    if policy.visual_adapter is not None:
        with torch.no_grad():
            policy.visual_adapter.condition_film[-1].weight.normal_(std=0.05)
            policy.visual_adapter.condition_query.weight.normal_(std=0.05)
            policy.visual_adapter.position_embedding.normal_(std=0.02)
    if policy.action_residual is not None:
        with torch.no_grad():
            policy.action_residual.fc3.weight.normal_(std=0.05)
    pixels = _uint8_pixels(batch=2)
    state = torch.zeros(2, 7)
    with torch.no_grad():
        expected = policy.predict_action(pixels, state, sample_conditions()[:2])

    path = tmp_path / f"checkpoint_{adapter_mode}_{action_mode}.pt"
    save_adapter_centric_checkpoint(
        path, policy, config,
        task_names=[model.task_names[0]],
        labels={"task_a": labels["task_a"]},
        metadata={"note": "roundtrip"},
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == ADAPTER_CENTRIC_CHECKPOINT_FORMAT
    loaded_config, loaded, loaded_labels, metadata = load_adapter_centric_checkpoint(
        path
    )
    assert loaded.adapter_mode == adapter_mode
    assert loaded.action_mode == action_mode
    assert metadata["note"] == "roundtrip"
    assert loaded_labels["task_a"].to_dict() == labels["task_a"].to_dict()
    with torch.no_grad():
        actual = loaded.predict_action(pixels, state, sample_conditions()[:2])
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert loaded.base_model.online_encoder.backbone.conv1.weight.requires_grad is False


def test_loaded_policy_remains_trainable(tmp_path):
    config, model, encoder, _, labels = _make_bundle(tmp_path)
    policy = build_adapter_centric_policy(
        config, model, encoder, adapter_mode="conditioned", action_mode="residual",
        adapter_kwargs={"condition_dim": model.embed_dim},
    )
    path = tmp_path / "trainable.pt"
    save_adapter_centric_checkpoint(
        path, policy, config, task_names=["task_a"], labels=labels,
    )
    _, loaded, _, _ = load_adapter_centric_checkpoint(path)
    groups = select_adapter_centric_parameters(loaded)
    assert set(groups) == {"interface", "adapter", "residual"}
    assert loaded.visual_adapter.training is False
    loaded.train()
    assert loaded.visual_adapter.training is True
