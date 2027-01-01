"""CPU tests for V2 plan-conditioned data, stage scheduling and images."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset

from experiments.robotwin_v2.data import PlanConditionedDataset, v2_collate_fn
from experiments.robotwin_v2.image import prepare_siglip_batch, raw_frames_to_numpy
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.schema import TaskPlan
from experiments.robotwin_v2.train_v2 import (
    apply_stage,
    build_optimizer,
    build_scheduler,
    parameter_groups,
    stage_schedule,
    sync_frozen_eval,
)
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    STATE_DIM,
    make_tiny_backbone,
    tiny_config,
)


PLAN_A = TaskPlan.from_dict(
    {
        "goal": "put the red block on the blue target",
        "steps": [
            {"skill": "pick", "arm": "left", "source": "red block"},
            {"skill": "place", "arm": "left", "source": "red block", "target": "blue target", "relation": "on"},
        ],
    }
)
PLAN_B = TaskPlan.from_dict(
    {
        "goal": "handover the green cube",
        "steps": [
            {"skill": "pick", "arm": "left", "source": "green cube"},
            {"skill": "handover", "arm": "both", "source": "green cube", "from_arm": "left", "to_arm": "right"},
        ],
    }
)


class _DummyBase(Dataset):
    task_names = ["task_a", "task_b"]

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return {
            "pixel_values": torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
            "state": torch.zeros(1, STATE_DIM),
            "action_sequence": torch.zeros(32, ACTION_DIM),
            "action_mask": torch.ones(32, dtype=torch.bool),
            "task_id": index,
        }


def test_plan_conditioned_dataset_attaches_current_subtask_and_collates():
    dataset = PlanConditionedDataset(_DummyBase(), {"task_a": PLAN_A, "task_b": PLAN_B}, step_index=1)
    assert len(dataset) == 2
    sample = dataset[0]
    assert sample["field_ids"]["skill"] == 1  # place
    assert "blue target" in sample["role_phrases"]["target"]
    batch = v2_collate_fn([dataset[0], dataset[1]])
    assert batch["role_phrases"][0]["task"].startswith("skill: place")
    assert batch["role_phrases"][1]["task"].startswith("skill: handover")
    assert batch["field_ids"]["skill"].tolist() == [1, 10]
    assert batch["pixel_values"].shape == (2, 1, 3, 8, 8)
    assert batch["task_id"].tolist() == [0, 1]


def test_plan_conditioned_dataset_reports_missing_plans_and_bad_step():
    with pytest.raises(KeyError):
        PlanConditionedDataset(_DummyBase(), {"task_a": PLAN_A})
    with pytest.raises(IndexError):
        PlanConditionedDataset(_DummyBase(), {"task_a": PLAN_A, "task_b": PLAN_B}, step_index=5)


def test_raw_frames_to_numpy_and_prepare_siglip_batch_with_fake_backbone():
    frames = torch.arange(2 * 1 * 3 * 4 * 5, dtype=torch.uint8).reshape(2, 1, 3, 4, 5)
    images = raw_frames_to_numpy(frames)
    assert len(images) == 2 and images[0].shape == (4, 5, 3)
    assert images[0].dtype == np.uint8
    with pytest.raises(ValueError):
        raw_frames_to_numpy(torch.zeros(2, 2, 3, 4, 5, dtype=torch.uint8))

    class FakeBackbone:
        device = torch.device("cpu")

        def preprocess_images(self, images):
            return {
                "pixel_values": torch.zeros(len(images), 16, 768),
                "pixel_attention_mask": torch.ones(len(images), 16, dtype=torch.long),
                "spatial_shapes": torch.tensor([[4, 4]] * len(images)),
            }

    output = prepare_siglip_batch(FakeBackbone(), frames)
    assert set(output) == {"pixel_values", "pixel_attention_mask", "spatial_shapes"}
    assert output["pixel_values"].shape == (2, 16, 768)


def _stage_config():
    return OmegaConf.create(
        [
            {
                "name": "s1",
                "epochs": 2,
                "vision": "frozen",
                "text": "frozen",
                "lrs": {
                    "vision": 0.0,
                    "text": 0.0,
                    "fusion": 1e-4,
                    "state": 1e-4,
                    "action": 1e-4,
                    "dynamics": 1e-4,
                    "progress": 1e-4,
                },
            },
            {
                "name": "s2",
                "epochs": 3,
                "vision": "last_1",
                "text": "frozen",
                "lrs": {
                    "vision": 1e-5,
                    "text": 0.0,
                    "fusion": 1e-4,
                    "state": 1e-4,
                    "action": 1e-4,
                    "dynamics": 1e-4,
                    "progress": 1e-4,
                },
            },
        ]
    )


def test_stage_schedule_and_progressive_unfreezing():
    config = tiny_config()
    config.training.epochs = 5
    config.training.stages = _stage_config()
    config.training.betas = [0.9, 0.99]
    config.training.weight_decay = 0.01
    schedule = stage_schedule(config)
    assert [(stage["name"], stage["start_epoch"], stage["end_epoch"]) for stage in schedule] == [
        ("s1", 1, 2),
        ("s2", 3, 5),
    ]
    config.training.epochs = 4
    with pytest.raises(ValueError):
        stage_schedule(config)

    backbone = make_tiny_backbone()
    policy = build_v2_policy(
        tiny_config(),
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
    )
    apply_stage(policy, schedule[0]["config"])
    assert not any(p.requires_grad for p in backbone.model.vision_model.parameters())
    assert not any(p.requires_grad for p in backbone.model.text_model.parameters())
    assert all(p.requires_grad for p in policy.fusion.parameters())
    groups = parameter_groups(policy, schedule[0]["config"])
    assert {group["group_name"] for group in groups} == {
        "fusion", "state", "action", "dynamics", "progress",
    }
    optimizer, _ = build_optimizer(policy, schedule[0]["config"], config, torch.device("cpu"))
    scheduler = build_scheduler(optimizer, total_steps=4, warmup_steps=2, lr_min_ratio=0.1)
    assert scheduler.lr_lambdas[0](0) == pytest.approx(0.5)
    assert scheduler.lr_lambdas[0](2) == pytest.approx(1.0)
    assert scheduler.lr_lambdas[0](4) == pytest.approx(0.1)
    optimizer.step()
    scheduler.step()
    assert optimizer.param_groups[0]["lr"] > 0

    apply_stage(policy, schedule[1]["config"])
    vision_layers = backbone.model.vision_model.encoder.layers
    assert not any(p.requires_grad for p in vision_layers[0].parameters())
    assert any(p.requires_grad for p in vision_layers[-1].parameters())
    assert not any(p.requires_grad for p in backbone.model.text_model.parameters())
    groups = parameter_groups(policy, schedule[1]["config"])
    assert {group["group_name"] for group in groups} == {
        "vision", "fusion", "state", "action", "dynamics", "progress",
    }
    # Frozen towers are put into eval mode while partially-tuned vision trains.
    policy.train()
    sync_frozen_eval(policy)
    assert backbone.model.text_model.training is False
    assert backbone.model.vision_model.training is True


def test_resolve_config_paths_saves_absolute_assets_without_mutating_source():
    from pathlib import Path

    from experiments.robotwin_v2.train_v2 import resolve_config_paths

    config = tiny_config()
    config.dataset.norm_stats_path = "data/robotwin_v2_cache/robotwin_stats.json"
    config.dataset.plans_path = "experiments/robotwin_v2/plans/subset.json"
    config.model.siglip = {"path": "/home/weiqi/models/SigLIP2-base"}
    resolved = resolve_config_paths(config)
    assert Path(resolved.dataset.norm_stats_path).is_absolute()
    assert Path(resolved.dataset.plans_path).is_absolute()
    assert resolved.model.siglip.path == "/home/weiqi/models/SigLIP2-base"
    assert resolved.dataset.norm_stats_path.endswith("data/robotwin_v2_cache/robotwin_stats.json")
    assert config.dataset.norm_stats_path == "data/robotwin_v2_cache/robotwin_stats.json"


class _FilterBase(Dataset):
    task_names = ["task_a", "task_b", "task_c"]
    episodes = [
        ["task_a/demo_clean/data/ep0.hdf5", 0, 2, 0, 0, None],
        ["task_b/demo_clean/data/ep0.hdf5", 1, 2, 0, 0, None],
        ["task_c/demo_clean/data/ep0.hdf5", 2, 1, 0, 0, None],
    ]
    ends = np.cumsum([2, 2, 1])

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, index):
        episode = int(self.ends.searchsorted(index, side="right"))
        _, task_id, length, *_ = self.episodes[episode]
        start = int(self.ends[episode]) - length
        return {
            "pixel_values": torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
            "state": torch.zeros(1, STATE_DIM),
            "action_sequence": torch.zeros(32, ACTION_DIM),
            "action_mask": torch.ones(32, dtype=torch.bool),
            "task_id": task_id,
            "offset": torch.tensor(index - start),
        }


def test_task_filter_keeps_only_selected_frames_and_remaps_task_ids():
    plans = {"task_a": PLAN_A, "task_b": PLAN_A, "task_c": PLAN_B}
    dataset = PlanConditionedDataset(
        _FilterBase(), plans, step_index=0, include_tasks=["task_a", "task_c"]
    )
    assert dataset.task_names == ["task_a", "task_c"]
    assert len(dataset) == 3
    assert [int(dataset[index]["task_id"]) for index in range(3)] == [0, 0, 1]
    assert [int(dataset[index]["offset"]) for index in range(3)] == [0, 1, 0]
    assert "green cube" in dataset[2]["role_phrases"]["source"]
    with pytest.raises(ValueError):
        PlanConditionedDataset(
            _FilterBase(), plans, include_tasks=["task_a", "missing_task"]
        )
    with pytest.raises(ValueError):
        PlanConditionedDataset(_FilterBase(), plans, include_tasks=[])


def test_resolve_config_paths_resolves_evaluation_split_paths():
    from pathlib import Path

    from experiments.robotwin_v2.train_v2 import resolve_config_paths

    config = tiny_config()
    config.dataset.norm_stats_path = "data/train/stats.json"
    config.dataset.plans_path = "plans/train.json"
    config.model.siglip = {"path": "/home/weiqi/models/SigLIP2-base"}
    config.evaluation = {
        "val": {
            "dataset_dir": "data/val",
            "index_path": "data/cache_val/episodes.json",
            "vectors_path": "data/cache_val/action_state.f32",
            "norm_stats_path": "data/cache_val/robotwin_stats.json",
            "plans_path": "plans/val.json",
            "tasks": ["turn_switch"],
            "batch_size": 4,
        }
    }
    resolved = resolve_config_paths(config)
    for field in (
        "dataset_dir", "index_path", "vectors_path", "norm_stats_path", "plans_path",
    ):
        assert Path(resolved.evaluation.val[field]).is_absolute(), field
    assert resolved.evaluation.val.tasks == ["turn_switch"]
    assert resolved.evaluation.val.batch_size == 4
    assert config.evaluation.val.dataset_dir == "data/val"


def test_resume_warmup_keeps_new_stage_warmup_and_handles_mid_stage():
    from experiments.robotwin_v2.train_v2 import resume_warmup_steps

    assert resume_warmup_steps(
        resumed=False,
        resume_stage=None,
        stage_name="stage1",
        start_epoch=1,
        stage_start_epoch=1,
        configured=20,
    ) == 20
    # Stage-boundary resume (full_v2: stage1 checkpoint -> start stage2) must keep warmup.
    assert resume_warmup_steps(
        resumed=True,
        resume_stage="stage1",
        stage_name="stage2",
        start_epoch=2,
        stage_start_epoch=2,
        configured=20,
    ) == 20
    # Mid-stage resume rebuilds optimizer/scheduler and starts without warmup.
    assert resume_warmup_steps(
        resumed=True,
        resume_stage="stage2",
        stage_name="stage2",
        start_epoch=3,
        stage_start_epoch=2,
        configured=20,
    ) == 0
