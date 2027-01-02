"""Tests for V2.2 grip-head / loss-weight decoupling (B2-G, B3-L)."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

from experiments.robotwin_v2.losses import action_chunk_loss
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    make_tiny_backbone,
    tiny_batch,
    tiny_config,
)


def _config(split: bool, mode: str | None) -> object:
    config = tiny_config()
    config.common.state_dim = 30
    config.model.state.per_arm_dim = 15
    config.model.action.representation = "relative_arm"
    config.model.action.arm_zero_init = True
    if split:
        config.model.action.independent_gripper_head = True
        config.model.action.gripper_hidden_dims = [16, 16]
    if mode is not None:
        config.training.gripper_loss_mode = mode
    if mode == "grouped":
        config.training.gripper_lambda = 1.0
    config.model.action_history = {
        "enabled": True,
        "embed_dim": 16,
        "hidden_dim": 16,
        "dropout": 0.0,
    }
    return config


def _policy(config: object):
    return build_v2_policy(
        config,
        backbone=make_tiny_backbone(),
        action_min=torch.full((ACTION_DIM,), -2.0),
        action_max=torch.full((ACTION_DIM,), 2.0),
        state_min=torch.full((30,), -1.0),
        state_max=torch.ones(30),
    )


def _batch() -> dict[str, torch.Tensor]:
    batch = tiny_batch(2)
    batch["state"] = torch.randn(2, 30)
    batch["future_state"] = torch.randn(2, 30)
    batch["previous_action"] = torch.randn(2, ACTION_DIM)
    batch["previous_action_mask"] = torch.tensor([True, False])
    batch["next_previous_action"] = torch.randn(2, ACTION_DIM)
    batch["next_previous_action_mask"] = torch.tensor([True, True])
    batch["current_qpos"] = torch.randn(2, 14) * 0.3
    batch["future_qpos"] = torch.randn(2, 14) * 0.3
    return batch


def test_gripper_loss_mode_auto_preserves_p15_behaviour():
    shared = _policy(_config(split=False, mode=None))
    split = _policy(_config(split=True, mode=None))
    assert shared.gripper_loss_mode == "weighted"
    assert split.gripper_loss_mode == "grouped"
    assert shared.uses_split_action_heads is False
    assert split.uses_split_action_heads is True


def test_shared_head_with_grouped_loss_b2g():
    policy = _policy(_config(split=False, mode="grouped"))
    policy.train()
    assert policy.uses_split_action_heads is False
    assert policy.gripper_loss_mode == "grouped"
    output = policy(**_batch())
    losses = output["losses"]
    assert "action_arm" in losses and "action_gripper" in losses
    torch.testing.assert_close(
        losses["action"], losses["action_arm"] + 1.0 * losses["action_gripper"]
    )
    output["loss"].backward()
    grads = [p.grad for p in policy.action_head.parameters() if p.grad is not None]
    assert grads and any(torch.count_nonzero(g) > 0 for g in grads)


def test_independent_head_with_weighted_loss_b3l_matches_b2_objective():
    policy = _policy(_config(split=True, mode="weighted"))
    policy.train()
    assert policy.uses_split_action_heads is True
    assert policy.gripper_loss_mode == "weighted"
    batch = _batch()
    output = policy(**batch)
    losses = output["losses"]
    assert "action_arm" not in losses and "action_gripper" not in losses
    expected = action_chunk_loss(
        output["action"],
        policy.normalize_action(batch["action_sequence"]),
        batch["action_mask"],
        loss_type="l1",
        use_action_mask=True,
        gripper_loss_weight=0.2,
    )
    torch.testing.assert_close(losses["action"], expected)
    # The independent gripper head is active and receives gradients.
    output["loss"].backward()
    grads = [
        p.grad
        for p in policy.action_head.gripper_head.parameters()
        if p.grad is not None
    ]
    assert grads and any(torch.count_nonzero(g) > 0 for g in grads)


def test_decoupled_configs_are_explicit():
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "ablations"
    expected = {
        "B2_causal_relarm_no_language.yaml": (False, "weighted"),
        "B2G_causal_relarm_grouped_no_language.yaml": (False, "grouped"),
        "B3L_causal_split_weighted_no_language.yaml": (True, "weighted"),
        "B3_causal_split_no_language.yaml": (True, "grouped"),
        "B4_causal_event_no_language.yaml": (True, "grouped"),
    }
    for name, (split, mode) in expected.items():
        config = OmegaConf.load(config_dir / name)
        assert config.model.action.representation == "relative_arm", name
        assert bool(config.model.action.get("independent_gripper_head", False)) is split, name
        assert config.training.gripper_loss_mode == mode, name
        assert int(config.dataset.action_shift) == 1, name
        if mode == "grouped":
            assert float(config.training.gripper_lambda) == 1.0, name
        if name.startswith("B3L"):
            # B3-L keeps the B2-equivalent gripper weight 0.2, no grouped lambda.
            assert float(config.training.gripper_loss_weight) == 0.2, name
            assert config.training.get("gripper_lambda", None) is None, name
