"""CPU tests for the plan-conditioned V2 RoboTwin inference adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.robotwin_v2.checkpoint import save_v2_checkpoint
from experiments.robotwin_v2.inference import V2Inference
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.schema import TaskPlan
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    STATE_DIM,
    make_tiny_policy,
    tiny_config,
)


PLAN = TaskPlan.from_dict(
    {
        "goal": "put the red block on the blue target",
        "steps": [
            {"skill": "pick", "arm": "left", "source": "red block"},
            {
                "skill": "place",
                "arm": "left",
                "source": "red block",
                "target": "blue target",
                "relation": "on",
            },
        ],
    }
)
PLAN2 = TaskPlan.from_dict(
    {
        "goal": "press the bell",
        "steps": [{"skill": "press", "arm": "right", "source": "bell"}],
    }
)


class _FakeTokenizer:
    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
        return_attention_mask=True,
    ):
        rows = []
        for text in texts:
            length = max(2, min(max_length, len(text.split()) + 1))
            rows.append([1 + (ord(char) % 120) for char in text[:length]])
        width = max(len(row) for row in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = torch.tensor(row)
            mask[index, : len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _FakeProcessor:
    def __call__(self, images, return_tensors="pt"):
        batch = len(images)
        return {
            "pixel_values": torch.zeros(batch, 16, 768),
            "pixel_attention_mask": torch.ones(batch, 16, dtype=torch.long),
            "spatial_shapes": torch.tensor([[4, 4]] * batch, dtype=torch.long),
        }


def _attach_fake_io(backbone) -> None:
    backbone.tokenizer = _FakeTokenizer()
    backbone.processor = _FakeProcessor()


def _observation() -> dict:
    return {
        "observation": {"head_camera": {"rgb": np.zeros((240, 320, 3), dtype=np.uint8)}},
        "endpose": {
            "left_endpose": np.zeros(7, dtype=np.float32),
            "left_gripper": np.zeros(1, dtype=np.float32),
            "right_endpose": np.zeros(7, dtype=np.float32),
            "right_gripper": np.zeros(1, dtype=np.float32),
        },
    }


def _config():
    config = tiny_config()
    config.dataset.camera_names = ["head_camera"]
    config.dataset.image_size = [32, 32]
    config.dataset.role_max_length = 64
    config.inference = {
        "action_execution_horizon": 16,
        "progress": {
            "success_threshold": 0.5,
            "failure_threshold": 0.5,
            "success_patience": 2,
            "failure_patience": 2,
            "max_retries": 1,
        },
    }
    return config


def test_inference_selects_unseen_task_plan_and_executes_16_step_queue():
    policy, backbone = make_tiny_policy()
    _attach_fake_io(backbone)
    inference = V2Inference(
        policy=policy,
        backbone=backbone,
        config=_config(),
        plans={"never_in_train": PLAN},
        task_name="never_in_train",
    )
    observation = _observation()
    with torch.inference_mode():
        chunk = inference.predict_chunk(observation)
    assert chunk.shape == (32, ACTION_DIM)
    assert np.isfinite(chunk).all()
    assert inference.manager.step_index == 0  # progress is disabled by default
    action = inference.step(observation)
    assert action.shape == (ACTION_DIM,)
    assert len(inference.queue) == 15
    # During open-loop queued execution no observation is needed.
    for _ in range(15):
        queued = inference.step(None)
        assert queued.shape == (ACTION_DIM,)
    assert len(inference.queue) == 0
    inference.reset()
    assert inference.manager.step_index == 0


def test_inference_requires_registered_plan_but_not_task_id_vocabulary():
    policy, backbone = make_tiny_policy()
    _attach_fake_io(backbone)
    inference = V2Inference(
        policy=policy,
        backbone=backbone,
        config=_config(),
        plans={"a": PLAN, "b": PLAN2},
    )
    with pytest.raises(ValueError):
        inference.predict_chunk(_observation())
    with pytest.raises(KeyError):
        inference.set_task("missing")
    inference.set_task("b")
    assert inference.current_subtask.skill == "press"
    inference.set_plan(PLAN)
    assert inference.current_subtask.skill == "pick"
    assert inference.task_name is None


def test_inference_loads_v2_checkpoint_and_plans_path(tmp_path: Path):
    policy, backbone = make_tiny_policy()
    config = _config()
    stats = {
        "robotwin2": {
            "action": {"min": [-1.0] * ACTION_DIM, "max": [1.0] * ACTION_DIM},
            "state": {"min": [-1.0] * STATE_DIM, "max": [1.0] * STATE_DIM},
        }
    }
    stats_path = tmp_path / "robotwin_stats.json"
    stats_path.write_text(json.dumps(stats))
    config.dataset.norm_stats_path = str(stats_path)
    policy = build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    checkpoint = tmp_path / "v2.pt"
    save_v2_checkpoint(checkpoint, policy, config, metadata={"plans_path": str(tmp_path / "plans.json")})
    plans_path = tmp_path / "plans.json"
    plans_path.write_text(json.dumps({"new": PLAN.to_dict()}))
    _attach_fake_io(backbone)
    inference = V2Inference(
        checkpoint_path=checkpoint,
        backbone=backbone,
        plans=plans_path,
        task_name="new",
    )
    with torch.inference_mode():
        chunk = inference.predict_chunk(_observation())
    assert chunk.shape == (32, ACTION_DIM)
    assert np.isfinite(chunk).all()
    assert inference.policy.training is False
