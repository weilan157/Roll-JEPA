"""CPU tests for V2 offline evaluation metrics and split configs."""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from experiments.robotwin_v2.metrics import (
    _accumulate_action,
    _batch_action_stats,
    _finalize_action,
    _new_action_acc,
    evaluate_policy,
    evaluation_config,
)
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    CHUNK,
    make_tiny_policy,
    tiny_batch,
    tiny_config,
)


def _metrics_for_prediction(prediction, target, mask, policy):
    acc = _new_action_acc()
    _accumulate_action(
        acc, _batch_action_stats(prediction, target, mask, policy, policy.gripper_loss_weight)
    )
    return _finalize_action(acc)


def test_action_metrics_are_zero_for_exact_prediction_and_respect_masks():
    torch.manual_seed(0)
    policy, _ = make_tiny_policy()
    target = torch.randn(2, CHUNK, ACTION_DIM)
    mask = torch.ones(2, CHUNK, dtype=torch.bool)
    mask[1, -4:] = False
    normalized_target = policy.normalize_action(target)
    metrics = _metrics_for_prediction(normalized_target, target, mask, policy)
    assert metrics["valid_action_steps"] == int(mask.sum())
    assert metrics["action_raw_mae"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["action_arm_mae"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["action_gripper_mae"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["action_normalized_weighted_l1"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["action_normalized_l1"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["gripper_accuracy"] == pytest.approx(1.0)
    assert len(metrics["mae_by_step"]) == CHUNK
    assert metrics["mae_by_step"][0] == pytest.approx(0.0, abs=1e-6)
    assert metrics["mae_by_step"][-1] == pytest.approx(0.0, abs=1e-6)


def test_action_metrics_report_raw_error_and_mask_invalid_steps():
    torch.manual_seed(1)
    policy, _ = make_tiny_policy()
    target = torch.zeros(2, CHUNK, ACTION_DIM)
    prediction = policy.normalize_action(torch.full_like(target, 0.1))
    mask = torch.ones(2, CHUNK, dtype=torch.bool)
    mask[0, 1:] = False
    metrics = _metrics_for_prediction(prediction, target, mask, policy)
    assert metrics["valid_action_steps"] == CHUNK + 1
    assert metrics["action_raw_mae"] == pytest.approx(0.1, abs=1e-6)
    assert metrics["mae_by_step"][0] == pytest.approx(0.1, abs=1e-6)
    assert metrics["mae_by_step"][1] == pytest.approx(0.1, abs=1e-6)
    # Raw zero target means gripper target is "closed" (<0.5), while the +0.1
    # prediction is still below 0.5 as well, so threshold accuracy is unchanged.
    assert metrics["gripper_accuracy"] == pytest.approx(1.0)


def test_evaluation_config_swaps_only_dataset_view_and_keeps_policy_bounds():
    base = tiny_config()
    base.dataset.dataset_dir = "data/train"
    base.dataset.plans_path = "plans/train.json"
    base.dataset.include_tasks = ["task_a", "task_b"]
    base.evaluation = {
        "val": {
            "dataset_dir": "data/val",
            "index_path": "data/cache_val/episodes.json",
            "vectors_path": "data/cache_val/action_state.f32",
            "norm_stats_path": "data/cache_val/robotwin_stats.json",
            "plans_path": "plans/val.json",
            "tasks": ["task_b"],
            "batch_size": 8,
            "num_workers": 2,
            "max_batches": 5,
        }
    }
    config = evaluation_config(base, "val")
    assert config.dataset.dataset_dir == "data/val"
    assert config.dataset.index_path == "data/cache_val/episodes.json"
    assert config.dataset.norm_stats_path == "data/cache_val/robotwin_stats.json"
    assert list(config.dataset.include_tasks) == ["task_b"]
    assert config.dataset.get("batch_size", None) is None
    assert config.dataset.get("tasks", None) is None
    assert base.dataset.dataset_dir == "data/train"
    assert list(base.dataset.include_tasks) == ["task_a", "task_b"]
    with pytest.raises(KeyError):
        evaluation_config(base, "blind")


def test_evaluate_policy_runs_with_prepared_batches(monkeypatch):
    policy, _ = make_tiny_policy()
    policy.eval()
    inputs = tiny_batch(batch=2)
    from experiments.robotwin_v2 import train_v2

    def fake_prepare(batch, policy_arg, config, device):
        return inputs

    monkeypatch.setattr(train_v2, "prepare_batch", fake_prepare)
    loader = [{"index": 0}, {"index": 1}]
    metrics = evaluate_policy(policy, loader, OmegaConf.create({}), "cpu")
    assert metrics["frames"] == 4
    assert metrics["valid_action_steps"] == 4 * CHUNK
    assert metrics["action_normalized_weighted_l1"] > 0
    assert metrics["next_action"] is not None
    assert metrics["next_action"]["valid_action_steps"] == 4 * CHUNK
    assert metrics["jepa"] is not None
    assert metrics["jepa"]["valid_frames"] == 4
    assert len(metrics["mae_by_step"]) == CHUNK
    assert policy.training is False


def test_aggregate_weights_task_metrics_by_valid_counts():
    from experiments.robotwin_v2.eval_v2 import _aggregate

    def task(action_l1, raw_mae, next_l1, jepa_mse, valid_frames, valid_steps, next_frames):
        return {
            "frames": valid_frames,
            "valid_frames": valid_frames,
            "valid_action_steps": valid_steps,
            "action_normalized_weighted_l1": action_l1,
            "action_normalized_l1": action_l1 + 0.1,
            "action_raw_mae": raw_mae,
            "action_arm_mae": raw_mae,
            "action_gripper_mae": raw_mae,
            "gripper_accuracy": 0.8,
            "pred_action_std": None,
            "target_action_std": None,
            "next_action": {
                "frames": valid_frames,
                "valid_frames": next_frames,
                "valid_action_steps": next_frames * 32,
                "normalized_weighted_l1": next_l1,
                "normalized_l1": next_l1,
                "raw_mae": raw_mae,
                "arm_mae": raw_mae,
                "gripper_mae": raw_mae,
                "gripper_accuracy": 0.5,
            },
            "jepa": {"valid_frames": valid_frames, "mse": jepa_mse, "cosine": 0.5},
        }

    by_task = {
        "a": task(0.2, 1.0, 0.4, 2.0, 10, 320, 5),
        "b": task(0.4, 2.0, 0.8, 4.0, 30, 960, 15),
    }
    overall = _aggregate(by_task)
    assert overall["frames"] == 40
    assert overall["valid_action_steps"] == 1280
    assert overall["action_normalized_weighted_l1"] == pytest.approx((0.2 * 10 + 0.4 * 30) / 40)
    assert overall["action_normalized_l1"] == pytest.approx((0.3 * 10 + 0.5 * 30) / 40)
    assert overall["action_raw_mae"] == pytest.approx((1.0 * 320 + 2.0 * 960) / 1280)
    assert overall["gripper_accuracy"] == pytest.approx(0.8)
    assert overall["next_action"]["valid_frames"] == 20
    assert overall["next_action"]["normalized_weighted_l1"] == pytest.approx(
        (0.4 * 5 + 0.8 * 15) / 20
    )
    assert overall["jepa"]["valid_frames"] == 40
    assert overall["jepa"]["mse"] == pytest.approx((2.0 * 10 + 4.0 * 30) / 40)
    assert overall["jepa"]["cosine"] == pytest.approx(0.5)
