"""Tests for V2.1 P1 A1: previous-executed-action history input."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from experiments.robotwin_v2.inference import V2Inference
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.state import PreviousActionEncoder
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    STATE_DIM,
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


def _history_config():
    config = tiny_config()
    config.model.action_history = {
        "enabled": True,
        "embed_dim": 16,
        "hidden_dim": 16,
        "dropout": 0.0,
    }
    return config


def _history_policy():
    config = _history_config()
    policy = build_v2_policy(
        config,
        backbone=make_tiny_backbone(),
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    return policy, config


def _history_batch(batch: int = 2) -> dict[str, torch.Tensor]:
    data = tiny_batch(batch=batch)
    data["previous_action"] = torch.randn(batch, ACTION_DIM)
    data["previous_action_mask"] = torch.tensor([True, False][:batch])
    data["next_previous_action"] = torch.randn(batch, ACTION_DIM)
    data["next_previous_action_mask"] = torch.tensor([True, True][:batch])
    return data


def test_p1_ablation_configs_enable_action_history_only():
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "ablations"
    full = OmegaConf.load(config_dir / "full_v2_prev_action.yaml")
    no_language = OmegaConf.load(config_dir / "full_v2_prev_action_no_language.yaml")
    assert bool(full.model.action_history.enabled) is True
    assert bool(no_language.model.action_history.enabled) is True
    assert full.model.semantic.mode == "normal"
    assert no_language.model.semantic.mode == "none"
    # The existing clean-full recipe stays unchanged.
    baseline = OmegaConf.load(config_dir / "full_v2.yaml")
    assert baseline.model.get("action_history", None) is None


def test_previous_action_encoder_masks_no_history_rows():
    torch.manual_seed(0)
    encoder = PreviousActionEncoder(action_dim=14, embed_dim=8, hidden_dim=8).eval()
    actions = torch.randn(2, 14)
    mask = torch.tensor([True, False])
    with torch.inference_mode():
        encoded = encoder(actions, mask)
        changed_masked = encoder(torch.stack([actions[0], torch.randn(14)]), mask)
        no_history = encoder(torch.randn(2, 14), torch.tensor([False, False]))
        zero_no_history = encoder(torch.zeros(2, 14), torch.tensor([False, False]))
    assert encoded.shape == (2, 8)
    assert torch.isfinite(encoded).all()
    torch.testing.assert_close(encoded[0], changed_masked[0])
    torch.testing.assert_close(encoded[1], changed_masked[1])
    torch.testing.assert_close(no_history, zero_no_history)
    with pytest.raises(ValueError):
        encoder(torch.randn(2, 13), mask)


def test_robotwin_dataset_history_fields_respect_episode_boundaries(monkeypatch):
    import dataloader.robotwin_dataset as module
    from dataloader.robotwin_dataset import RoboTwinDataset

    lengths = [4, 3]
    total = sum(lengths)
    vectors = np.arange(total * 30, dtype=np.float32).reshape(total, 30)
    dataset = object.__new__(RoboTwinDataset)
    dataset.chunk = 2
    dataset.use_proprio = True
    dataset.cameras = ["head_camera"]
    dataset.size = (4, 4)
    dataset.root = Path(".")
    dataset.episodes = [["ep0", 0, 4, 0, 0, None], ["ep1", 0, 3, 0, 0, None]]
    dataset.ends = np.cumsum(lengths, dtype=np.int64)
    dataset.vectors = vectors
    dataset.frames = np.arange(total, dtype=np.int32)
    dataset.steps = np.arange(4)
    monkeypatch.setattr(
        module,
        "read_images",
        lambda *args, **kwargs: torch.zeros(2, 1, 3, 4, 4),
    )

    def raw(index: int) -> torch.Tensor:
        return torch.from_numpy(vectors[index, :14])

    first = dataset[0]
    assert first["previous_action_mask"].item() is False
    assert torch.count_nonzero(first["previous_action"]) == 0
    assert first["next_previous_action_mask"].item() is True
    assert torch.equal(first["next_previous_action"], raw(1))  # a_{t+h-1}=a_1

    second = dataset[1]
    assert second["previous_action_mask"].item() is True
    assert torch.equal(second["previous_action"], raw(0))
    assert torch.equal(second["next_previous_action"], raw(2))

    # Episode boundary: index 4 is t=0 of the second episode.
    episode_start = dataset[4]
    assert episode_start["previous_action_mask"].item() is False
    assert torch.count_nonzero(episode_start["previous_action"]) == 0
    assert episode_start["next_previous_action_mask"].item() is True
    assert torch.equal(episode_start["next_previous_action"], raw(5))

    # Last frame: future target is masked, so next history is zeroed as well.
    last = dataset[6]
    assert last["previous_action_mask"].item() is True
    assert torch.equal(last["previous_action"], raw(5))
    assert last["next_previous_action_mask"].item() is False
    assert torch.count_nonzero(last["next_previous_action"]) == 0


def test_policy_action_history_changes_joint_not_world():
    torch.manual_seed(1)
    policy, _ = _history_policy()
    policy.train()
    batch = _history_batch(batch=2)
    output = policy(**batch)
    assert output["joint"].shape == (2, 176)  # 160 base + 16 history
    assert output["world"].shape == (2, 64)
    assert output["previous_action_embedding"].shape == (2, 16)
    assert output["action"].shape == (2, 32, ACTION_DIM)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
        for parameter in policy.previous_action_encoder.parameters()
    )

    policy.eval()
    changed = {
        key: value.clone() if torch.is_tensor(value) else {name: item.clone() for name, item in value.items()}
        for key, value in batch.items()
    }
    changed["previous_action"][0] += 5.0
    with torch.inference_mode():
        before = policy(**batch)
        after = policy(**changed)
    # World latent (JEPA target path) is deliberately history-independent.
    torch.testing.assert_close(before["world"], after["world"])
    # The masked (no-history) row is unchanged; the valid row changes.
    torch.testing.assert_close(before["joint"][1], after["joint"][1])
    assert not torch.allclose(before["joint"][0], after["joint"][0])
    torch.testing.assert_close(before["action"][1], after["action"][1])
    assert not torch.allclose(before["action"][0], after["action"][0])


def test_policy_action_history_requires_current_and_next_history():
    policy, _ = _history_policy()
    policy.train()
    batch = _history_batch(batch=2)
    no_current = {
        key: value
        for key, value in batch.items()
        if key not in ("previous_action", "previous_action_mask")
    }
    with pytest.raises(ValueError, match="previous_action is required"):
        policy(**no_current)

    no_next = {
        key: value
        for key, value in batch.items()
        if key not in ("next_previous_action", "next_previous_action_mask")
    }
    with pytest.raises(ValueError, match="next_previous_action is required"):
        policy(**no_next)


def test_inference_feeds_last_executed_action_as_history():
    config = _config()
    config.model.action_history = {
        "enabled": True,
        "embed_dim": 16,
        "hidden_dim": 16,
        "dropout": 0.0,
    }
    backbone = make_tiny_backbone()
    policy = build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    _attach_fake_io(backbone)
    inference = V2Inference(
        policy=policy,
        backbone=backbone,
        config=config,
        plans={"never_in_train": PLAN},
        task_name="never_in_train",
    )
    captured: list[dict] = []
    original_predict = policy.predict

    def wrapped_predict(**kwargs):
        captured.append(kwargs)
        return original_predict(**kwargs)

    policy.predict = wrapped_predict  # type: ignore[method-assign]
    observation = _observation()
    first = inference.step(observation)
    assert len(captured) == 1
    assert captured[0]["previous_action_mask"].item() is False
    assert torch.count_nonzero(captured[0]["previous_action"]) == 0
    last = first
    for _ in range(15):
        last = inference.step(None)
    assert len(captured) == 1
    np.testing.assert_allclose(inference._previous_action, last)

    # Queue is empty: the next plan call must condition on the last executed act.
    inference.step(observation)
    assert len(captured) == 2
    assert captured[1]["previous_action_mask"].item() is True
    np.testing.assert_allclose(
        captured[1]["previous_action"][0].detach().cpu().numpy(), last
    )

    inference.reset()
    assert inference._previous_action is None
    inference.predict_chunk(observation)
    assert captured[-1]["previous_action_mask"].item() is False
    assert inference._previous_action is None
