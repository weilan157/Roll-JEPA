"""Tests for V2.1 P1.5 A3: relative arm actions, split gripper/event head, 30D inference."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from experiments.robotwin_v2.action import ARM_DIMS, GRIPPER_DIMS, BimanualActionHead, GripperHead
from experiments.robotwin_v2.inference import V2Inference
from experiments.robotwin_v2.losses import (
    derive_gripper_events,
    gripper_event_loss,
    grouped_action_loss,
)
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    make_tiny_backbone,
    tiny_batch,
    tiny_config,
)
from experiments.robotwin_v2.tests.test_v2_inference import (
    PLAN,
    _attach_fake_io,
    _config,
    _observation,
)


def _qpos14(batch: int = 2, seed: int = 3) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 14, generator=generator) * 0.3


def _relative_config(split: bool = False, events: bool = False, history: bool = True):
    config = tiny_config()
    config.common.state_dim = 30
    config.model.state.per_arm_dim = 15
    config.model.action.representation = "relative_arm"
    config.model.action.arm_zero_init = True
    if split:
        config.model.action.independent_gripper_head = True
        config.model.action.gripper_hidden_dims = [16, 16]
        config.training.gripper_lambda = 1.0
    if events:
        config.model.action.event_head = True
        config.training.lambdas.event = 0.5
        config.training.event_pos_weight = 20.0
    if history:
        config.model.action_history = {
            "enabled": True,
            "embed_dim": 16,
            "hidden_dim": 16,
            "dropout": 0.0,
        }
    return config


def _relative_policy(config, state_dim: int = 30, action_min=None, action_max=None):
    backbone = make_tiny_backbone()
    return build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -2.0) if action_min is None else action_min,
        action_max=torch.full((ACTION_DIM,), 2.0) if action_max is None else action_max,
        state_min=torch.full((state_dim,), -1.0),
        state_max=torch.ones(state_dim),
    ), backbone


def _relative_batch(batch: int = 2, state_dim: int = 30) -> dict[str, torch.Tensor]:
    data = tiny_batch(batch=batch)
    data["state"] = torch.randn(batch, state_dim)
    data["future_state"] = torch.randn(batch, state_dim)
    data["previous_action"] = torch.randn(batch, ACTION_DIM)
    data["previous_action_mask"] = torch.tensor([True, False][:batch])
    data["next_previous_action"] = torch.randn(batch, ACTION_DIM)
    data["next_previous_action_mask"] = torch.tensor([True, True][:batch])
    data["current_qpos"] = _qpos14(batch)
    data["future_qpos"] = _qpos14(batch, seed=9)
    # Make gripper commands clearly open/closed around the 0.5 threshold.
    data["action_sequence"][0, :, [6, 13]] = torch.tensor([0.8, 0.1])
    data["action_sequence"][0, 16:, [6, 13]] = torch.tensor([0.1, 0.8])
    data["next_action_sequence"][0, :, [6, 13]] = torch.tensor([0.1, 0.8])
    data["next_action_sequence"][0, 20:, [6, 13]] = torch.tensor([0.8, 0.1])
    return data


def test_default_action_head_keeps_original_state_dict_keys():
    head = BimanualActionHead(
        input_dim=8,
        hidden_dims=(16, 16),
        action_chunk_size=4,
        action_dim=14,
    )
    keys = list(head.state_dict().keys())
    assert any(key.startswith("net.0.") for key in keys)
    assert keys[-2].startswith("net.") and keys[-2].endswith(".weight")
    output = head(torch.randn(2, 8))
    assert output.shape == (2, 4, 14)


def test_relative_shared_head_zero_delta_reproduces_current_arm_qpos():
    head = BimanualActionHead(
        input_dim=8,
        hidden_dims=(16,),
        action_chunk_size=4,
        action_dim=14,
        representation="relative_arm",
        arm_zero_init=True,
    )
    head.eval()
    joint = torch.randn(2, 8)
    reference = torch.randn(2, 12)
    parts = head.forward_parts(joint, arm_reference_norm=reference)
    # Zero-initialized arm rows: decoded arms are exactly the measured reference.
    torch.testing.assert_close(
        parts["action"][..., list(ARM_DIMS)],
        reference.unsqueeze(1).expand(-1, 4, -1),
    )
    torch.testing.assert_close(parts["arm_delta"], torch.zeros(2, 4, 12))
    # Gripper rows are absolute, not relative/delta: initialized non-zero.
    assert torch.count_nonzero(parts["action"][..., list(GRIPPER_DIMS)]) > 0
    final = head.net[-1]
    arm_rows = torch.zeros(4, 14, dtype=torch.bool)
    arm_rows[:, list(ARM_DIMS)] = True
    assert torch.count_nonzero(final.weight[arm_rows.reshape(-1)]) == 0
    assert torch.count_nonzero(final.weight[~arm_rows.reshape(-1)]) > 0
    # A non-zero delta shifts every arm channel by the same step offset.
    with torch.no_grad():
        final.weight[arm_rows.reshape(-1)] = 0.01
    parts2 = head.forward_parts(joint, arm_reference_norm=reference)
    expected_delta = (head.net[-1].bias.reshape(4, 14)[:, list(ARM_DIMS)])
    torch.testing.assert_close(
        parts2["action"][..., list(ARM_DIMS)],
        reference.unsqueeze(1) + expected_delta.unsqueeze(0),
    )


def test_relative_decode_normalizes_measured_arm_qpos_and_matches_at_init():
    config = _relative_config()
    policy, _ = _relative_policy(config)
    policy.eval()
    qpos = _qpos14(2)
    joint = torch.randn(2, 4 * 32 + 32 + 16)
    with torch.inference_mode():
        parts = policy.action_parts(joint, qpos)
        decoded_raw = policy.denormalize_action(parts["action"])
    expected_raw_arm = torch.cat([qpos[:, :6], qpos[:, 7:13]], dim=-1)
    torch.testing.assert_close(
        decoded_raw[..., list(ARM_DIMS)],
        expected_raw_arm.unsqueeze(1).expand(-1, 32, -1),
        atol=1e-4,
        rtol=1e-4,
    )


def test_relative_shared_head_forward_uses_qpos_and_trains():
    config = _relative_config()
    policy, _ = _relative_policy(config)
    policy.train()
    batch = _relative_batch()
    with pytest.raises(ValueError, match="current_qpos"):
        policy(**{k: v for k, v in batch.items() if k != "current_qpos"})
    output = policy(**batch)
    assert output["action"].shape == (2, 32, 14)
    assert output["next_action"].shape == (2, 32, 14)
    assert "action_arm" not in output["losses"]  # shared head keeps weighted loss
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    grads = [p.grad for p in policy.action_head.parameters() if p.grad is not None]
    assert any(torch.count_nonzero(g) > 0 for g in grads)
    # The arm rows start at zero but receive gradient through the decoded arms.
    final = policy.action_head.net[-1]
    arm_rows = torch.zeros(32, 14, dtype=torch.bool)
    arm_rows[:, list(ARM_DIMS)] = True
    assert torch.count_nonzero(final.weight.grad[arm_rows.reshape(-1)]) > 0
    assert torch.count_nonzero(final.weight.grad[~arm_rows.reshape(-1)]) > 0


def test_split_gripper_and_event_head_grouped_losses():
    config = _relative_config(split=True, events=True)
    policy, _ = _relative_policy(config)
    policy.train()
    batch = _relative_batch()
    output = policy(**batch)
    for key in (
        "action",
        "action_arm",
        "action_gripper",
        "next_action",
        "next_action_arm",
        "next_action_gripper",
        "event",
        "next_event",
        "event_positives",
    ):
        assert key in output["losses"], key
        assert torch.isfinite(output["losses"][key]), key
    assert output["gripper_events"].shape == (2, 32, 4)
    assert output["next_gripper_events"].shape == (2, 32, 4)
    # Independent gripper head parameters exist and are separate from the arm trunk.
    assert isinstance(policy.action_head.gripper_head, GripperHead)
    assert not any("gripper_head" in name for name in policy.action_head.trunk.state_dict())
    assert output["losses"]["action_arm"].item() >= 0
    assert output["losses"]["action_gripper"].item() >= 0
    output["loss"].backward()
    grip_grads = [p.grad for p in policy.action_head.gripper_head.parameters() if p.grad is not None]
    assert grip_grads and any(torch.count_nonzero(g) > 0 for g in grip_grads)
    event_grads = [p.grad for p in policy.action_head.gripper_head.event.parameters() if p.grad is not None]
    assert event_grads and any(torch.count_nonzero(g) > 0 for g in event_grads)


def test_grouped_action_loss_weights_arms_and_gripper_explicitly():
    target = torch.zeros(2, 4, 14)
    arm_only = target.clone()
    arm_only[..., list(ARM_DIMS)] = 1.0
    grip_only = target.clone()
    grip_only[..., list(GRIPPER_DIMS)] = 1.0
    mask = torch.ones(2, 4, dtype=torch.bool)
    arm_result = grouped_action_loss(arm_only, target, mask, gripper_loss_weight=1.0)
    assert arm_result["arm"].item() == pytest.approx(1.0)
    assert arm_result["gripper"].item() == pytest.approx(0.0)
    assert arm_result["loss"].item() == pytest.approx(1.0)
    grip_result = grouped_action_loss(grip_only, target, mask, gripper_loss_weight=1.0)
    assert grip_result["gripper"].item() == pytest.approx(1.0)
    assert grip_result["loss"].item() == pytest.approx(1.0)
    grip_low = grouped_action_loss(grip_only, target, mask, gripper_loss_weight=0.2)
    assert grip_low["loss"].item() == pytest.approx(0.2)


def test_derive_gripper_events_orders_open_close_and_masks_missing_history():
    steps = 6
    target = torch.zeros(2, steps, 14)
    # Left gripper: closed -> open at step 1 -> closed at step 4.
    target[0, :, 6] = torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    # Right gripper: open from the start, closed at step 2.
    target[0, :, 13] = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    target[1, :, 6] = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target[1, :, 13] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    previous = torch.zeros(2, 14)
    previous[0, 6] = 0.0
    previous[0, 13] = 1.0
    previous_mask = torch.tensor([True, False])
    action_mask = torch.ones(2, steps, dtype=torch.bool)
    events, valid = derive_gripper_events(target, previous, previous_mask, action_mask)
    # Batch 0: left opens at step 1, closes at step 4; right closes at step 2.
    assert events[0, :, 0].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]  # left open
    assert events[0, :, 1].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # left close
    assert events[0, :, 2].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # right open
    assert events[0, :, 3].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]  # right close
    assert valid[0].tolist() == [True] * steps
    # Batch 1 has no history: step 0 is masked, and later steps are within-chunk only.
    assert valid[1, 0].item() is False
    assert valid[1, 1:].all()
    assert events[1, :, 0].sum().item() == 0.0
    assert events[1, :, 1].sum().item() == 0.0
    logits = torch.zeros(2, steps, 4, requires_grad=True)
    result = gripper_event_loss(
        logits, target, previous, previous_mask, action_mask, pos_weight=20.0
    )
    assert result["positives"].item() == pytest.approx(3.0)
    assert result["valid"].item() == pytest.approx(11.0)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert logits.grad is not None and torch.count_nonzero(logits.grad) > 0


def test_a3_configs_encode_causal_raw_protocol_and_heads():
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "ablations"
    expected = {
        "B0_causal_no_language": {"state_dim": 16, "per_arm_dim": 8, "qpos": False},
        "B1_causal_qpos_no_language": {"state_dim": 30, "per_arm_dim": 15, "qpos": True},
        "B2_causal_relarm_no_language": {
            "state_dim": 30,
            "per_arm_dim": 15,
            "qpos": True,
            "representation": "relative_arm",
            "split": False,
        },
        "B3_causal_split_no_language": {
            "state_dim": 30,
            "per_arm_dim": 15,
            "qpos": True,
            "representation": "relative_arm",
            "split": True,
            "event": False,
        },
        "B4_causal_event_no_language": {
            "state_dim": 30,
            "per_arm_dim": 15,
            "qpos": True,
            "representation": "relative_arm",
            "split": True,
            "event": True,
        },
    }
    for name, spec in expected.items():
        config = OmegaConf.load(config_dir / f"{name}.yaml")
        assert int(config.common.state_dim) == spec["state_dim"], name
        assert int(config.model.state.per_arm_dim) == spec["per_arm_dim"], name
        assert int(config.dataset.action_shift) == 1, name
        assert "raw_cache" in str(config.dataset.index_path), name
        assert config.model.semantic.mode == "none", name
        assert bool(config.model.action_history.enabled) is True, name
        assert config.training.epochs == 3 and config.training.seed == 8, name
        action_cfg = config.model.action
        assert str(action_cfg.get("representation", "absolute")) == spec.get(
            "representation", "absolute"
        ), name
        assert bool(action_cfg.get("independent_gripper_head", False)) is spec.get(
            "split", False
        ), name
        assert bool(action_cfg.get("event_head", False)) is spec.get("event", False), name
        if spec["qpos"]:
            assert str(config.dataset.norm_stats_path).endswith("robotwin_stats_qpos.json")
            assert "qpos_state.f32" in str(config.dataset.qpos_vectors_path)
            assert "qpos_state.f32" in str(config.evaluation.val.qpos_vectors_path)
            assert "qpos_state.f32" in str(config.evaluation.blind.qpos_vectors_path)
        else:
            assert "robotwin_stats_qpos.json" not in str(config.dataset.norm_stats_path)
            assert config.dataset.get("qpos_vectors_path", None) is None


def test_a2_and_relative_inference_accept_30d_state_observation():
    for relative in (False, True):
        config = _config()
        config.common.state_dim = 30
        config.model.state.per_arm_dim = 15
        config.model.action_history = {
            "enabled": True,
            "embed_dim": 16,
            "hidden_dim": 16,
            "dropout": 0.0,
        }
        if relative:
            config.model.action.representation = "relative_arm"
            config.model.action.arm_zero_init = True
        backbone = make_tiny_backbone()
        policy = build_v2_policy(
            config,
            backbone=backbone,
            action_min=torch.full((ACTION_DIM,), -2.0),
            action_max=torch.full((ACTION_DIM,), 2.0),
            state_min=torch.full((30,), -1.0),
            state_max=torch.ones(30),
        )
        _attach_fake_io(backbone)
        inference = V2Inference(
            policy=policy,
            backbone=backbone,
            config=config,
            plans={"click_bell": PLAN},
            task_name="click_bell",
        )
        observation = _observation()
        # 1) Explicit prebuilt 30D state; qpos reference is read from its qpos slots.
        state30 = np.linspace(-0.5, 0.5, 30, dtype=np.float32)
        obs30 = {**observation, "state30": state30}
        state, qpos = inference.robot_state_and_qpos(obs30)
        torch.testing.assert_close(state, torch.from_numpy(state30).reshape(1, -1))
        expected_qpos = np.concatenate([state30[8:15], state30[23:30]])
        torch.testing.assert_close(
            qpos, torch.from_numpy(expected_qpos).reshape(1, -1)
        )
        with torch.inference_mode():
            chunk = inference.predict_chunk(obs30)
        assert chunk.shape == (32, ACTION_DIM) and np.isfinite(chunk).all()
        if relative:
            # Zero-init arm delta -> predicted arm commands equal measured arm qpos.
            qpos_t = torch.from_numpy(expected_qpos).float()
            expected_arm = torch.cat([qpos_t[:6], qpos_t[7:13]])
            torch.testing.assert_close(
                torch.from_numpy(chunk[0, list(ARM_DIMS)]), expected_arm, atol=1e-4, rtol=1e-4
            )

        # 2) 14D qpos observation assembled with the endpose 16D state.
        qpos14 = np.linspace(-0.4, 0.4, 14, dtype=np.float32)
        obs_q = {**observation, "qpos": qpos14}
        state_q, qpos_q = inference.robot_state_and_qpos(obs_q)
        endpose = torch.from_numpy(
            np.concatenate(
                [
                    np.zeros(7, np.float32),
                    np.zeros(1, np.float32),
                    np.zeros(7, np.float32),
                    np.zeros(1, np.float32),
                ]
            )
        ).reshape(1, -1)
        expected_state = torch.cat(
            [endpose[:, :8], torch.from_numpy(qpos14[:7]).reshape(1, 7), endpose[:, 8:], torch.from_numpy(qpos14[7:]).reshape(1, 7)],
            dim=-1,
        )
        torch.testing.assert_close(state_q, expected_state)
        torch.testing.assert_close(qpos_q, torch.from_numpy(qpos14).reshape(1, -1))

        # 3) Missing qpos/state30 fails with an actionable error.
        inference.reset()
        with pytest.raises(ValueError, match="state30"):
            inference.predict_chunk(observation)


def test_stitched_episode_event_f1_counts_initial_command_transition():
    from experiments.robotwin_v2.self_history_rollout_probe import _stitched_event_metrics

    target = np.zeros((3, 14), dtype=np.float32)
    target[:, 6] = 1.0  # left open for the whole executed sequence
    prev = np.zeros(14, dtype=np.float32)  # initial command: left closed, right closed
    pred = target.copy()
    result = _stitched_event_metrics(
        {0: [pred]},
        {0: [target]},
        {0: prev},
        {0: "task"},
    )
    # Prepending the initial command makes the closed->open transition at step 0
    # observable: target and prediction both open at the first executed step.
    assert result["stitched_steps"] == 4
    assert result["overall"]["tp"] == 1
    assert result["overall"]["fn"] == 0
    assert result["overall"]["fp"] == 0
    assert result["episodes_with_target_events"] == 1
    assert result["episodes_with_predicted_events"] == 1
    # A prediction that stays closed misses the opening event.
    missed = np.zeros_like(pred)
    missed_result = _stitched_event_metrics(
        {0: [missed]},
        {0: [target]},
        {0: prev},
        {0: "task"},
    )
    assert missed_result["overall"]["tp"] == 0
    assert missed_result["overall"]["fn"] == 1
    assert missed_result["overall"]["fp"] == 0
