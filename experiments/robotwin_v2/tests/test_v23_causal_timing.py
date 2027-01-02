"""Tests for V2.1 P1.5 causal raw-frame action windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def test_robotwin_dataset_causal_action_shift_windows(monkeypatch):
    import dataloader.robotwin_dataset as module
    from dataloader.robotwin_dataset import RoboTwinDataset

    lengths = [6, 3]
    total = sum(lengths)
    vectors = np.arange(total * 30, dtype=np.float32).reshape(total, 30)
    dataset = object.__new__(RoboTwinDataset)
    dataset.chunk = 2
    dataset.action_shift = 1
    dataset.use_proprio = False
    dataset.cameras = ["head_camera"]
    dataset.size = (4, 4)
    dataset.root = Path(".")
    dataset.episodes = [["ep0", 0, 6, 0, 0, None], ["ep1", 0, 3, 0, 0, None]]
    dataset.ends = np.cumsum(lengths, dtype=np.int64)
    dataset.vectors = vectors
    dataset.frames = np.arange(total, dtype=np.int32)
    monkeypatch.setattr(
        module, "read_images", lambda *args, **kwargs: torch.zeros(2, 1, 3, 4, 4)
    )

    def actions(index):
        return torch.from_numpy(vectors[index, :14])

    # Episode 0, t=0: target a_1..a_2; the active/last command at row 0 is a_0
    # (home drive target), so causal history is a_0 with mask=True; future obs
    # t+2, its last command is a_2, next target a_3..a_4.
    first = dataset[0]
    assert torch.equal(first["action_sequence"], torch.stack([actions(1), actions(2)]))
    assert first["action_mask"].tolist() == [True, True]
    assert torch.equal(first["next_action_sequence"], torch.stack([actions(3), actions(4)]))
    assert first["next_action_mask"].tolist() == [True, True]
    assert first["previous_action_mask"].item() is True
    assert torch.equal(first["previous_action"], actions(0))
    assert first["next_previous_action_mask"].item() is True
    assert torch.equal(first["next_previous_action"], actions(2))
    assert bool(first["future_observation_mask"]) is True

    # t=5 (near end): current target [a_6(valid? no), ...] -> first step a_6 invalid,
    # second opposite; action mask all false since t+1=6 == length.
    last = dataset[5]
    assert last["action_mask"].tolist() == [False, False]
    assert bool(last["future_observation_mask"]) is False
    assert last["previous_action_mask"].item() is True
    assert torch.equal(last["previous_action"], actions(5))
    assert last["next_previous_action_mask"].item() is False
    assert torch.count_nonzero(last["next_previous_action"]) == 0

    # Episode boundary: local index 6 is t=0 of episode 1, start raw row 6.
    ep1 = dataset[6]
    assert ep1["previous_action_mask"].item() is True
    assert torch.equal(ep1["previous_action"], actions(6))
    assert torch.equal(ep1["action_sequence"], torch.stack([actions(7), actions(8)]))
    assert ep1["next_action_mask"].tolist() == [False, False]  # t+3 >= length 3
    assert ep1["next_previous_action_mask"].item() is True  # t+2 = 2 < 3
    assert torch.equal(ep1["next_previous_action"], actions(8))

    # Legacy behaviour is unchanged when action_shift=0.
    dataset.action_shift = 0
    legacy = dataset[0]
    assert torch.equal(legacy["action_sequence"], torch.stack([actions(0), actions(1)]))
    assert legacy["previous_action_mask"].item() is False
    assert torch.count_nonzero(legacy["previous_action"]) == 0
    assert torch.equal(legacy["next_previous_action"], actions(1))
    assert torch.equal(legacy["next_action_sequence"], torch.stack([actions(2), actions(3)]))


def test_causal_inference_seeds_initial_history_from_current_drive_targets():
    from experiments.robotwin_v2.inference import V2Inference
    from experiments.robotwin_v2.policy import build_v2_policy
    from experiments.robotwin_v2.tests.helpers import (
        ACTION_DIM,
        STATE_DIM,
        make_tiny_backbone,
        tiny_config,
    )
    from experiments.robotwin_v2.tests.test_v2_inference import (
        PLAN,
        _attach_fake_io,
        _config,
        _observation,
    )

    for action_shift, expect_seed in ((1, True), (0, False)):
        config = _config()
        config.model.action_history = {
            "enabled": True,
            "embed_dim": 16,
            "hidden_dim": 16,
            "dropout": 0.0,
        }
        config.dataset.action_shift = action_shift
        backbone = make_tiny_backbone()
        policy = build_v2_policy(
            config,
            backbone=backbone,
            action_min=torch.full((ACTION_DIM,), -2.0),
            action_max=torch.full((ACTION_DIM,), 2.0),
            state_min=torch.full((STATE_DIM,), -1.0),
            state_max=torch.ones(STATE_DIM),
        )
        _attach_fake_io(backbone)
        inference = V2Inference(
            policy=policy,
            backbone=backbone,
            config=config,
            plans={"click_bell": PLAN},
            task_name="click_bell",
            device="cpu",
        )
        drive = np.linspace(0.0, 1.0, 14, dtype=np.float32)
        observation = _observation()
        observation["joint_action"] = {"vector": drive}
        inputs = inference._model_inputs(observation, 0)
        assert inputs["previous_action_mask"].item() is expect_seed
        if expect_seed:
            torch.testing.assert_close(
                inputs["previous_action"][0], torch.from_numpy(drive)
            )
        else:
            assert torch.count_nonzero(inputs["previous_action"]) == 0
        # After an action is executed the last own command replaces the seed.
        inference._previous_action = np.full(14, 0.25, dtype=np.float32)
        after = inference._model_inputs(observation, 0)
        assert after["previous_action_mask"].item() is True
        torch.testing.assert_close(
            after["previous_action"][0], torch.full((14,), 0.25)
        )
