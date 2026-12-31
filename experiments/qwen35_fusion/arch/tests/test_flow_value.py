"""CPU-only tests for the P1-B flow-matching action and V/Q value experts."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.flow_value import (  # noqa: E402
    FLOW_CHECKPOINT_FORMAT,
    FLOW_VERSION,
    FlowActionHead,
    FlowVQPolicy,
    ValueExpert,
    load_flow_checkpoint,
    save_flow_checkpoint,
)
from experiments.qwen35_fusion.interface import (  # noqa: E402
    AdditiveConditionEncoder,
    StructuredConditionEncoder,
    build_object_vocab,
)
from experiments.qwen35_fusion.tests.helpers import (  # noqa: E402
    make_tiny_model,
    sample_conditions,
)


def _tiny_flow_head(context_dim: int = 39) -> FlowActionHead:
    return FlowActionHead(
        context_dim=context_dim,
        action_chunk_size=4,
        action_dim=7,
        hidden_dim=24,
        depth=2,
        time_dim=16,
        dropout=0.0,
    )


def _tiny_value_expert(context_dim: int = 39) -> ValueExpert:
    return ValueExpert(
        context_dim=context_dim,
        action_chunk_size=4,
        action_dim=7,
        hidden_dim=24,
        depth=2,
        dropout=0.0,
    )


def _tiny_encoder(kind: str, base, conditions) -> torch.nn.Module:
    vocab = build_object_vocab(conditions)
    if kind == "mlp":
        encoder = StructuredConditionEncoder(
            base.embed_dim,
            object_vocab=vocab,
            max_steps=4,
            field_dim=8,
            step_dim=8,
            hidden_dim=24,
        )
    else:
        encoder = AdditiveConditionEncoder(
            base.embed_dim,
            object_vocab=vocab,
            max_steps=4,
            field_dim=8,
            field_dropout=0.0,
        )
    return encoder.eval()


def _tiny_inputs(batch: int = 2, seed: int = 123):
    generator = torch.Generator().manual_seed(seed)
    pixel_values = torch.randint(
        0, 256, (batch, 1, 1, 3, 32, 32), dtype=torch.uint8, generator=generator
    )
    state = torch.randn(batch, 7, generator=generator) * 0.2
    conditions = sample_conditions()[:batch]
    return pixel_values, state, conditions


class _PreferSecondCandidateExpert(ValueExpert):
    """Test double: for K=2, always assigns the higher score to candidate 1."""

    def forward_q(self, context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        batch = actions.shape[0]
        ranks = torch.arange(batch, device=actions.device) % 2
        return ranks.to(dtype=actions.dtype).unsqueeze(-1)


# ---------------------------------------------------------------------------
# FlowActionHead
# ---------------------------------------------------------------------------


def test_flow_action_head_shapes_and_config():
    torch.manual_seed(0)
    head = FlowActionHead(
        context_dim=12,
        action_chunk_size=4,
        action_dim=7,
        hidden_dim=24,
        depth=2,
        time_dim=16,
        dropout=0.0,
    )
    context = torch.randn(3, 12)
    actions = torch.randn(3, 4, 7)
    times = torch.tensor([0.0, 0.5, 1.0])

    velocity = head(context, actions, times)
    assert velocity.shape == (3, 4, 7)
    assert torch.isfinite(velocity).all()
    torch.testing.assert_close(head(context, actions.flatten(1), times), velocity)

    time_features = head.time_embedding(times)
    assert time_features.shape == (3, 16)
    assert torch.isfinite(time_features).all()
    assert not torch.allclose(time_features[0], time_features[1])

    config = head.config_dict()
    assert config == {
        "context_dim": 12,
        "action_chunk_size": 4,
        "action_dim": 7,
        "hidden_dim": 24,
        "depth": 2,
        "time_dim": 16,
        "dropout": 0.0,
    }
    rebuilt = FlowActionHead(**config)
    rebuilt.load_state_dict(head.state_dict(), strict=True)
    torch.testing.assert_close(rebuilt(context, actions, times), velocity)


def test_flow_action_head_validation():
    head = FlowActionHead(
        context_dim=8,
        action_chunk_size=2,
        action_dim=3,
        hidden_dim=8,
        depth=1,
        time_dim=4,
        dropout=0.0,
    )
    context = torch.randn(2, 8)
    actions = torch.randn(2, 2, 3)
    times = torch.full((2,), 0.5)

    with pytest.raises(ValueError, match="context shape"):
        head(torch.randn(2, 7), actions, times)
    with pytest.raises(ValueError, match="noisy_actions"):
        head(context, torch.randn(2, 2, 4), times)
    with pytest.raises(ValueError, match="flow times"):
        head(context, actions, torch.tensor([0.5, 1.5]))
    with pytest.raises(ValueError, match="positive integer"):
        FlowActionHead(context_dim=8, action_chunk_size=0)
    with pytest.raises(ValueError, match="dropout"):
        FlowActionHead(dropout=1.0)
    with pytest.raises(ValueError, match="action_mask"):
        head.flow_matching_loss(
            context, actions, torch.ones(2, 1, dtype=torch.bool), times=times
        )


def test_flow_matching_loss_fits_tiny_batch_and_respects_mask():
    torch.manual_seed(11)
    head = FlowActionHead(
        context_dim=12,
        action_chunk_size=4,
        action_dim=7,
        hidden_dim=32,
        depth=2,
        time_dim=16,
        dropout=0.0,
    )
    context = torch.randn(4, 12)
    actions = torch.randn(4, 4, 7) * 0.5
    noise = torch.randn_like(actions)
    times = torch.tensor([0.1, 0.3, 0.6, 0.9])

    optimizer = torch.optim.Adam(head.parameters(), lr=1e-2)
    with torch.no_grad():
        initial_loss, initial_info = head.flow_matching_loss(
            context, actions, noise=noise, times=times
        )
    assert initial_info["valid_entries"] == 4 * 4 * 7
    assert torch.isfinite(initial_loss)
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = head.flow_matching_loss(
            context, actions, noise=noise, times=times
        )
        loss.backward()
        optimizer.step()
    assert torch.isfinite(loss)
    assert loss.item() < initial_loss.item() * 0.25, (
        initial_loss.item(),
        loss.item(),
    )

    # Masked loss must equal the MSE over valid action entries only.
    with torch.no_grad():
        x_t = (
            (1.0 - times.view(-1, 1, 1)) * actions
            + times.view(-1, 1, 1) * noise
        )
        velocity = head(context, x_t, times)
        squared = (velocity - (noise - actions)).square()
        mask = torch.zeros(4, 4, dtype=torch.bool)
        mask[0, :2] = True
        mask[1, 0] = True
        mask[2, 3] = True
        expected = (squared * mask[..., None]).sum() / (mask.sum() * 7)
        masked_loss, info = head.flow_matching_loss(
            context, actions, mask, noise=noise, times=times
        )
        torch.testing.assert_close(masked_loss, expected)
        assert info["valid_entries"] == int(mask.sum()) * 7
        assert info["loss"] == pytest.approx(float(masked_loss))

        all_false = torch.zeros(4, 4, dtype=torch.bool)
        zero_loss, zero_info = head.flow_matching_loss(
            context, actions, all_false, noise=noise, times=times
        )
        assert zero_loss.item() == 0.0
        assert zero_info["valid_entries"] == 0

    # Exercise the default random noise/time path as well.
    torch.manual_seed(21)
    random_loss, random_info = head.flow_matching_loss(context, actions)
    assert torch.isfinite(random_loss)
    assert 0.0 <= random_info["mean_time"] <= 1.0


def test_flow_action_head_sampling_shape_reproducibility_and_integration():
    torch.manual_seed(5)
    head = FlowActionHead(
        context_dim=12,
        action_chunk_size=4,
        action_dim=7,
        hidden_dim=24,
        depth=2,
        time_dim=16,
        dropout=0.0,
    )
    context = torch.randn(3, 12)
    noise = torch.randn(3, 2, 4, 7)

    samples = head.sample(context, num_samples=2, steps=4, noise=noise)
    assert samples.shape == (3, 2, 4, 7)
    assert torch.isfinite(samples).all()
    torch.testing.assert_close(
        samples, head.sample(context, num_samples=2, steps=4, noise=noise)
    )
    torch.testing.assert_close(
        samples,
        head.sample(
            context, num_samples=2, steps=4, noise=noise.reshape(6, 4, 7)
        ),
    )

    # Same generator seed reproduces samples; generator noise matches explicit noise.
    sample_a = head.sample(
        context, num_samples=2, steps=4, generator=torch.Generator().manual_seed(9)
    )
    sample_b = head.sample(
        context, num_samples=2, steps=4, generator=torch.Generator().manual_seed(9)
    )
    torch.testing.assert_close(sample_a, sample_b)
    expected_noise = torch.randn(
        (3, 2, 4, 7), generator=torch.Generator().manual_seed(17)
    )
    torch.testing.assert_close(
        head.sample(context, num_samples=2, steps=4, noise=expected_noise),
        head.sample(
            context, num_samples=2, steps=4, generator=torch.Generator().manual_seed(17)
        ),
    )

    # Context expansion order: candidate 0 of K=2 equals the K=1 sample when
    # the corresponding noise rows are equal.
    noise_k2 = torch.randn(3, 2, 4, 7, generator=torch.Generator().manual_seed(31))
    one = head.sample(
        context, num_samples=1, steps=4, noise=noise_k2[:, 0].unsqueeze(1)
    )
    two = head.sample(context, num_samples=2, steps=4, noise=noise_k2)
    torch.testing.assert_close(two[:, 0], one[:, 0])
    flat = head.sample(context, num_samples=1, steps=4, noise=noise_k2[:, 0])
    torch.testing.assert_close(flat, one)

    # A constant velocity v integrates to x(0) = noise - v over t=1 -> 0.
    constant = FlowActionHead(
        context_dim=12,
        action_chunk_size=4,
        action_dim=7,
        hidden_dim=8,
        depth=1,
        time_dim=8,
        dropout=0.0,
    )
    with torch.no_grad():
        constant.output.weight.zero_()
        constant.output.bias.fill_(0.25)
    fixed_noise = torch.randn(2, 4, 7)
    integrated = constant.sample(context[:2], steps=4, noise=fixed_noise)
    torch.testing.assert_close(integrated[:, 0], fixed_noise - 0.25)

    with pytest.raises(ValueError, match="positive integer"):
        head.sample(context, steps=0)
    with pytest.raises(ValueError, match="Expected noise"):
        head.sample(context, num_samples=2, noise=noise[:, :1])


# ---------------------------------------------------------------------------
# ValueExpert
# ---------------------------------------------------------------------------


def test_value_expert_shapes_and_losses_backprop():
    torch.manual_seed(7)
    expert = ValueExpert(
        context_dim=12,
        action_chunk_size=4,
        action_dim=7,
        hidden_dim=24,
        depth=2,
        dropout=0.0,
    )
    context = torch.randn(3, 12)
    actions = torch.randn(3, 4, 7)

    v = expert.forward_v(context)
    q = expert.forward_q(context, actions)
    assert v.shape == (3, 1)
    assert q.shape == (3, 1)
    assert torch.isfinite(v).all()
    assert torch.isfinite(q).all()
    config = expert.config_dict()
    assert config == {
        "context_dim": 12,
        "action_chunk_size": 4,
        "action_dim": 7,
        "hidden_dim": 24,
        "depth": 2,
        "dropout": 0.0,
    }
    rebuilt = ValueExpert(**config)
    rebuilt.load_state_dict(expert.state_dict(), strict=True)
    torch.testing.assert_close(rebuilt.forward_v(context), v)
    torch.testing.assert_close(rebuilt.forward_q(context, actions), q)

    v_target = torch.randn(3, 1)
    v_loss = expert.v_loss(v, v_target)
    torch.testing.assert_close(v_loss, F.mse_loss(v, v_target))
    assert v_loss.ndim == 0
    v_loss.backward()
    assert expert.v_output.weight.grad is not None
    assert expert.v_mlp[1].weight.grad is not None
    assert expert.q_output.weight.grad is None
    expert.zero_grad(set_to_none=True)

    # One-dimensional targets are accepted and unsqueezed to [B, 1].
    q_target = torch.randn(3)
    q_loss = expert.q_loss(q, q_target)
    torch.testing.assert_close(q_loss, F.mse_loss(q, q_target.unsqueeze(-1)))
    torch.testing.assert_close(
        expert.v_loss(v, 0.5), F.mse_loss(v, torch.full_like(v, 0.5))
    )
    q_loss.backward()
    assert expert.q_output.weight.grad is not None
    assert expert.q_mlp[1].weight.grad is not None
    assert expert.v_output.weight.grad is None

    with pytest.raises(ValueError, match="Q target"):
        expert.q_loss(q, torch.randn(2, 1))
    with pytest.raises(ValueError, match="actions"):
        expert.forward_q(context, actions[:, :, :3])
    with pytest.raises(ValueError, match="V prediction"):
        expert.v_loss(torch.randn(3, 2), torch.randn(3, 2))


# ---------------------------------------------------------------------------
# FlowVQPolicy
# ---------------------------------------------------------------------------


def test_flow_vq_policy_context_and_k1(tmp_path):
    _, base = make_tiny_model(tmp_path)
    base.eval()
    conditions = sample_conditions()
    encoder = _tiny_encoder("mlp", base, conditions)
    flow = _tiny_flow_head(context_dim=base.action_mlp_input_dim).eval()
    policy = FlowVQPolicy(base, encoder, flow, flow_steps=3, num_samples=1).eval()

    assert policy.camera_names == ("robot0_eye_in_hand",)
    assert policy.history_len == 1
    assert policy.context_dim == base.action_mlp_input_dim == 39
    assert policy.embed_dim == base.embed_dim
    assert policy.flow_steps == 3
    assert policy.num_samples == 1
    assert policy.selection == "q"

    pixel_values, state, chosen = _tiny_inputs(batch=2)
    context = policy.build_context(pixel_values, state, chosen)
    assert context.shape == (2, 39)
    assert torch.isfinite(context).all()
    with torch.no_grad():
        features = base.encode(pixel_values[:, 0])
        task_embedding = encoder.forward_conditions(
            chosen, device=base.action_min.device
        )
        expected = torch.cat(
            [
                features,
                base.task_projection(task_embedding),
                base.normalize_state(state),
            ],
            dim=-1,
        )
    torch.testing.assert_close(context, expected)

    # [B, C, 3, H, W], [B, 1, 7] state (as collated by the training loader) and
    # context_from_batch all produce the same context.
    torch.testing.assert_close(
        policy.build_context(pixel_values[:, 0], state, chosen), context
    )
    torch.testing.assert_close(
        policy.build_context(pixel_values, state.unsqueeze(1), chosen), context
    )
    torch.testing.assert_close(
        policy.context_from_batch(
            {"pixel_values": pixel_values, "state": state.unsqueeze(1)},
            conditions=chosen,
        ),
        context,
    )
    torch.testing.assert_close(
        policy.context_from_batch(
            {"pixel_values": pixel_values[:, 0], "state": state}, conditions=chosen
        ),
        context,
    )
    torch.testing.assert_close(
        policy.context_from_batch(
            {"pixel_values": pixel_values[:, 0], "state": state},
            task_embedding=task_embedding,
        ),
        context,
    )

    torch.manual_seed(123)
    with torch.no_grad():
        actions = policy.predict_action(pixel_values, state, chosen)
    assert actions.shape == (2, 4, 7)
    assert torch.isfinite(actions).all()
    torch.manual_seed(123)
    with torch.no_grad():
        repeated = policy.predict_action(pixel_values, state, chosen)
    torch.testing.assert_close(actions, repeated)
    torch.testing.assert_close(
        policy.denormalize_action(actions), base.denormalize_action(actions)
    )
    torch.testing.assert_close(
        policy.normalize_action(actions), base.normalize_action(actions)
    )

    torch.manual_seed(123)
    with torch.no_grad():
        candidates = policy.sample_candidates(pixel_values, state, chosen)
    assert candidates.shape == (2, 1, 4, 7)
    torch.testing.assert_close(candidates[:, 0], actions)


def test_flow_vq_policy_k2_value_selection(tmp_path):
    _, base = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    encoder = _tiny_encoder("mlp", base, conditions)
    flow = _tiny_flow_head(context_dim=base.action_mlp_input_dim).eval()
    value = _tiny_value_expert(context_dim=base.action_mlp_input_dim).eval()
    policy = FlowVQPolicy(
        base,
        encoder,
        flow,
        value_expert=value,
        flow_steps=3,
        num_samples=2,
        selection="q",
    ).eval()
    first_policy = FlowVQPolicy(
        base,
        encoder,
        flow,
        value_expert=None,
        flow_steps=3,
        num_samples=2,
        selection="first",
    ).eval()
    preferring = FlowVQPolicy(
        base,
        encoder,
        flow,
        value_expert=_PreferSecondCandidateExpert(
            context_dim=base.action_mlp_input_dim,
            action_chunk_size=4,
            action_dim=7,
            hidden_dim=24,
            depth=1,
            dropout=0.0,
        ).eval(),
        flow_steps=3,
        num_samples=2,
        selection="q",
    ).eval()
    missing_value = FlowVQPolicy(
        base,
        encoder,
        flow,
        value_expert=None,
        flow_steps=2,
        num_samples=2,
        selection="q",
    ).eval()

    pixel_values, state, chosen = _tiny_inputs(batch=2)
    with torch.no_grad():
        context = policy.build_context(pixel_values, state, chosen)
        torch.manual_seed(2024)
        candidates = policy.flow_head.sample(
            context, num_samples=2, steps=policy.flow_steps
        )
        assert candidates.shape == (2, 2, 4, 7)
        flat_context = context.repeat_interleave(2, dim=0)
        expected_q = policy.value_expert.forward_q(
            flat_context, candidates.reshape(4, 4, 7)
        ).reshape(2, 2)
        expected_selected = candidates[
            torch.arange(2), expected_q.argmax(dim=1)
        ]

        torch.manual_seed(2024)
        selected = policy.predict_action(pixel_values, state, chosen)
        torch.testing.assert_close(selected, expected_selected)
        for index in range(2):
            assert any(
                torch.allclose(selected[index], candidates[index, candidate])
                for candidate in range(2)
            )

        torch.manual_seed(2024)
        first = first_policy.predict_action(pixel_values, state, chosen)
        torch.testing.assert_close(first, candidates[:, 0])

        torch.manual_seed(2024)
        forced = preferring.predict_action(pixel_values, state, chosen)
        torch.testing.assert_close(forced, candidates[:, 1])

    with pytest.raises(ValueError, match="value_expert"):
        missing_value.predict_action(pixel_values, state, chosen)


def test_flow_vq_policy_input_validation(tmp_path):
    _, base = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    encoder = _tiny_encoder("mlp", base, conditions)
    flow = _tiny_flow_head(context_dim=base.action_mlp_input_dim).eval()
    policy = FlowVQPolicy(base, encoder, flow, flow_steps=2).eval()
    pixel_values, state, chosen = _tiny_inputs(batch=2)

    with pytest.raises(ValueError, match="history"):
        policy.build_context(
            torch.zeros(2, 2, 1, 3, 32, 32, dtype=torch.uint8), state, chosen
        )
    with pytest.raises(ValueError, match="camera"):
        policy.build_context(
            torch.zeros(2, 2, 3, 32, 32, dtype=torch.uint8), state, chosen
        )
    with pytest.raises(ValueError, match="conditions"):
        policy.build_context(pixel_values, state, chosen[:1])
    with pytest.raises(ValueError, match="state is required"):
        policy.predict_action(pixel_values, None, chosen)
    with pytest.raises(ValueError, match="exactly one"):
        policy.build_context(
            pixel_values, state, chosen, task_embedding=torch.zeros(2, 16)
        )
    with pytest.raises(ValueError, match="exactly one"):
        policy.context_from_batch(
            {"pixel_values": pixel_values[:, 0], "state": state}
        )
    with pytest.raises(ValueError, match="selection"):
        FlowVQPolicy(base, encoder, flow, selection="max")
    with pytest.raises(ValueError, match="history_len"):
        FlowVQPolicy(base, encoder, flow, history_len=2)
    with pytest.raises(ValueError, match="flow_steps"):
        FlowVQPolicy(base, encoder, flow, flow_steps=0)
    with pytest.raises(ValueError, match="flow_head.context_dim"):
        FlowVQPolicy(base, encoder, _tiny_flow_head(context_dim=38))


# ---------------------------------------------------------------------------
# Checkpoint roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("encoder_kind", "use_value", "num_samples", "selection"),
    [
        ("mlp", True, 2, "q"),
        ("additive", True, 2, "q"),
        ("mlp", False, 2, "first"),
    ],
)
def test_flow_checkpoint_roundtrip(
    tmp_path, encoder_kind, use_value, num_samples, selection
):
    _, base = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    encoder = _tiny_encoder(encoder_kind, base, conditions)
    flow = _tiny_flow_head(context_dim=base.action_mlp_input_dim).eval()
    value = (
        _tiny_value_expert(context_dim=base.action_mlp_input_dim).eval()
        if use_value
        else None
    )
    policy = FlowVQPolicy(
        base,
        encoder,
        flow,
        value_expert=value,
        flow_steps=3,
        num_samples=num_samples,
        selection=selection,
    ).eval()

    # Saving must not mutate the live config but must force pretrained=False.
    policy.base_model.config.model.vision_encoder.pretrained = True
    path = save_flow_checkpoint(
        tmp_path / f"flow_{encoder_kind}_{use_value}.pt",
        policy,
        metadata={"test": True, "encoder": encoder_kind, "value": use_value},
    )
    assert path.exists()
    assert policy.base_model.config.model.vision_encoder.pretrained is True

    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["format"] == FLOW_CHECKPOINT_FORMAT == "roll_jepa_flowvq"
    assert payload["version"] == FLOW_VERSION == 1
    for key in (
        "base_config",
        "base_task_names",
        "base_model_state_dict",
        "encoder_config",
        "encoder_state_dict",
        "flow_config",
        "flow_state_dict",
        "sampling_config",
        "metadata",
    ):
        assert key in payload
    assert payload["base_config"]["model"]["vision_encoder"]["pretrained"] is False
    assert payload["base_task_names"] == list(base.task_names)
    assert payload["sampling_config"] == {
        "flow_steps": 3,
        "num_samples": num_samples,
        "selection": selection,
        "camera_names": ["robot0_eye_in_hand"],
        "history_len": 1,
    }
    assert ("value_config" in payload) is use_value
    assert ("value_state_dict" in payload) is use_value
    if use_value:
        assert payload["value_config"] == value.config_dict()
    assert payload["encoder_config"] == encoder.config_dict()
    assert payload["flow_config"] == flow.config_dict()

    loaded_config, loaded, metadata = load_flow_checkpoint(path)
    assert metadata == payload["metadata"]
    assert loaded_config.model.vision_encoder.pretrained is False
    assert isinstance(loaded, FlowVQPolicy)
    assert not loaded.training
    assert isinstance(loaded.condition_encoder, type(encoder))
    assert (loaded.value_expert is not None) is use_value
    assert loaded.flow_steps == 3
    assert loaded.num_samples == num_samples
    assert loaded.selection == selection
    assert loaded.camera_names == ("robot0_eye_in_hand",)
    assert loaded.history_len == 1
    for name in ("base_model", "condition_encoder", "flow_head", "value_expert"):
        original = getattr(policy, name)
        restored = getattr(loaded, name)
        if original is None:
            assert restored is None
            continue
        restored_state = restored.state_dict()
        for key, tensor in original.state_dict().items():
            torch.testing.assert_close(restored_state[key], tensor)

    pixel_values, state, chosen = _tiny_inputs(batch=2)
    torch.manual_seed(77)
    with torch.no_grad():
        expected = policy.predict_action(pixel_values, state, chosen)
    torch.manual_seed(77)
    with torch.no_grad():
        actual = loaded.predict_action(pixel_values, state, chosen)
    torch.testing.assert_close(actual, expected)

    if encoder_kind == "mlp" and use_value:
        stats_path = tmp_path / "tiny_stats.json"
        override_config, override_policy, _ = load_flow_checkpoint(
            path, norm_stats_path=stats_path
        )
        assert override_config.dataset.norm_stats_path == str(stats_path)
        assert override_policy.flow_steps == 3
