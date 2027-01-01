"""Tests for V2.1 P1 A2: measured joint qpos as an optional state input."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.build_qpos_cache import build_split, extend_state_bounds
from experiments.robotwin_v2.state import BimanualStateEncoder
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    STATE_DIM,
    make_tiny_backbone,
    tiny_batch,
    tiny_config,
)
from experiments.robotwin_v2.train_v2 import resolve_config_paths


def test_robotwin_dataset_assembles_measured_qpos_into_30d_state(monkeypatch):
    import dataloader.robotwin_dataset as module
    from dataloader.robotwin_dataset import RoboTwinDataset

    lengths = [4, 3]
    total = sum(lengths)
    vectors = np.arange(total * 30, dtype=np.float32).reshape(total, 30)
    qpos_vectors = np.arange(total * 14, dtype=np.float32).reshape(total, 14) + 1000.0
    dataset = object.__new__(RoboTwinDataset)
    dataset.chunk = 2
    dataset.use_proprio = True
    dataset.cameras = ["head_camera"]
    dataset.size = (4, 4)
    dataset.root = Path(".")
    dataset.episodes = [["ep0", 0, 4, 0, 0, None], ["ep1", 0, 3, 0, 0, None]]
    dataset.ends = np.cumsum(lengths, dtype=np.int64)
    dataset.vectors = vectors
    dataset.qpos_vectors = qpos_vectors
    dataset.frames = np.arange(total, dtype=np.int32)
    dataset.steps = np.arange(4)
    monkeypatch.setattr(
        module,
        "read_images",
        lambda *args, **kwargs: torch.zeros(2, 1, 3, 4, 4),
    )

    sample = dataset[1]  # episode0, t=1, future index=3
    poses = torch.from_numpy(vectors[[1, 3], 14:])
    qpos = torch.from_numpy(qpos_vectors[[1, 3]])
    expected_state = torch.cat(
        [poses[0, :8], qpos[0, :7], poses[0, 8:], qpos[0, 7:]], dim=0
    ).unsqueeze(0)
    expected_future = torch.cat(
        [poses[1, :8], qpos[1, :7], poses[1, 8:], qpos[1, 7:]], dim=0
    ).unsqueeze(0)
    assert sample["state"].shape == (1, 30)
    assert sample["future_state"].shape == (1, 30)
    torch.testing.assert_close(sample["state"], expected_state)
    torch.testing.assert_close(sample["future_state"], expected_future)
    # A1 history fields remain aligned with the same retained-frame index.
    torch.testing.assert_close(
        sample["previous_action"], torch.from_numpy(vectors[0, :14])
    )
    assert sample["previous_action_mask"].item() is True

    # Without qpos_vectors_path the legacy 16-D state behavior is unchanged.
    dataset.qpos_vectors = None
    legacy = dataset[1]
    assert legacy["state"].shape == (1, STATE_DIM)
    torch.testing.assert_close(legacy["state"], poses[:1])
    torch.testing.assert_close(legacy["future_state"], poses[1:])


def test_state_encoder_accepts_30d_state_with_per_arm_qpos():
    encoder = BimanualStateEncoder(
        per_arm_dim=15, embed_dim=16, hidden_dim=16
    ).eval()
    with torch.inference_mode():
        output = encoder(torch.randn(2, 30))
    assert output["flat"].shape == (2, 32)
    assert torch.isfinite(output["flat"]).all()
    with pytest.raises(ValueError):
        encoder(torch.randn(2, 16))


def test_history_policy_with_qpos_state_forward():
    config = tiny_config()
    config.model.state.per_arm_dim = 15
    config.model.action_history = {
        "enabled": True,
        "embed_dim": 16,
        "hidden_dim": 16,
        "dropout": 0.0,
    }
    policy = build_v2_policy(
        config,
        backbone=make_tiny_backbone(),
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((30,), -1.0),
        state_max=torch.ones(30),
    )
    policy.train()
    batch = tiny_batch(batch=2)
    batch["state"] = torch.randn(2, 30)
    batch["future_state"] = torch.randn(2, 30)
    batch["previous_action"] = torch.randn(2, ACTION_DIM)
    batch["previous_action_mask"] = torch.tensor([True, False])
    batch["next_previous_action"] = torch.randn(2, ACTION_DIM)
    batch["next_previous_action_mask"] = torch.tensor([True, True])
    output = policy(**batch)
    assert output["action"].shape == (2, 32, ACTION_DIM)
    assert output["joint"].shape == (2, 176)  # unchanged downstream dims
    assert output["world"].shape == (2, 64)
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
        for parameter in policy.state_encoder.parameters()
    )


def test_a2_configs_enable_qpos_state_and_resolve_paths():
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "ablations"
    for name, semantic_mode in (
        ("full_v2_prev_action_qpos.yaml", "normal"),
        ("full_v2_prev_action_no_language_qpos.yaml", "none"),
    ):
        config = OmegaConf.load(config_dir / name)
        assert int(config.common.state_dim) == 30
        assert int(config.model.state.per_arm_dim) == 15
        assert bool(config.model.action_history.enabled) is True
        assert config.model.semantic.mode == semantic_mode
        assert str(config.dataset.norm_stats_path).endswith("robotwin_stats_qpos.json")
        assert "qpos_state.f32" in str(config.dataset.qpos_vectors_path)
        assert "qpos_state.f32" in str(config.evaluation.val.qpos_vectors_path)
        assert "qpos_state.f32" in str(config.evaluation.blind.qpos_vectors_path)
        resolved = resolve_config_paths(config)
        assert Path(resolved.dataset.qpos_vectors_path).is_absolute()
        assert Path(resolved.evaluation.val.qpos_vectors_path).is_absolute()
        assert Path(resolved.evaluation.blind.qpos_vectors_path).is_absolute()


def test_extend_state_bounds_places_qpos_per_arm():
    old_min = list(range(0, 16))
    old_max = list(range(100, 116))
    qpos_min = np.arange(0, 14, dtype=np.float32)
    qpos_max = np.arange(100, 114, dtype=np.float32)
    new_min, new_max = extend_state_bounds(old_min, old_max, qpos_min, qpos_max)
    assert len(new_min) == 30 and len(new_max) == 30
    assert new_min[:8] == old_min[:8]
    assert new_min[8:15] == qpos_min[:7].tolist()
    assert new_min[15:23] == old_min[8:16]
    assert new_min[23:30] == qpos_min[7:].tolist()
    assert new_max[23:30] == qpos_max[7:].tolist()


def test_build_qpos_cache_selects_retained_frames_and_extends_stats(tmp_path):
    data_root = tmp_path / "data"
    cache = data_root / "robotwin_v2_cache_train"
    cache.mkdir(parents=True)
    qpos_root = tmp_path / "qpos"

    rows = {
        "episode0": np.arange(4 * 14, dtype=np.float32).reshape(4, 14),
        "episode1": (np.arange(3 * 14, dtype=np.float32).reshape(3, 14) + 1000.0),
    }
    for stem, qpos in rows.items():
        path = qpos_root / "raw" / "click_bell" / "demo_clean" / f"{stem}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            left_arm=qpos[:, :6],
            left_gripper_norm=qpos[:, 6],
            right_arm=qpos[:, 7:13],
            right_gripper_norm=qpos[:, 13],
        )
    episodes = [
        ["click_bell/demo_clean/data/episode0.hdf5", 0, 2, 0, 0, None],
        ["click_bell/demo_clean/data/episode1.hdf5", 0, 1, 0, 0, None],
    ]
    (cache / "episodes.json").write_text(json.dumps({"meta": {}, "episodes": episodes}))
    np.asarray([0, 2, 0], dtype=np.int32).tofile(cache / "frames.i32")
    stats = {
        "robotwin2": {
            "meta": {},
            "action": {"min": [-1.0] * 14, "max": [1.0] * 14},
            "state": {"min": [0.0] * 16, "max": [1.0] * 16},
        }
    }
    (cache / "robotwin_stats.json").write_text(json.dumps(stats))

    meta = build_split("train", data_root=data_root, qpos_root=qpos_root)
    built = np.fromfile(cache / "qpos_state.f32", dtype=np.float32).reshape(-1, 14)
    expected = np.concatenate([rows["episode0"][[0, 2]], rows["episode1"][[0]]], axis=0)
    torch.testing.assert_close(torch.from_numpy(built), torch.from_numpy(expected))
    qpos_stats = json.loads((cache / "robotwin_stats_qpos.json").read_text())["robotwin2"]
    assert len(qpos_stats["state"]["min"]) == 30
    assert len(qpos_stats["state"]["max"]) == 30
    qpos_min = built.min(axis=0)
    assert np.allclose(qpos_stats["state"]["min"][8:15], qpos_min[:7])
    assert meta["frames"] == 3 and meta["episodes"] == 2
    assert (cache / "qpos_meta.json").exists()


def test_qpos_state_probe_conditions_only_replace_qpos_slots():
    from experiments.robotwin_v2.qpos_state_probe import _condition_inputs

    torch.manual_seed(0)
    base = {"state": torch.randn(2, 30)}
    center = torch.randn(30)
    correct = _condition_inputs(base, "correct", center)
    torch.testing.assert_close(correct["state"], base["state"])
    mean = _condition_inputs(base, "mean_qpos", center)
    torch.testing.assert_close(mean["state"][:, 8:15], center[8:15].expand(2, 7))
    torch.testing.assert_close(mean["state"][:, 23:30], center[23:30].expand(2, 7))
    torch.testing.assert_close(mean["state"][:, :8], base["state"][:, :8])
    torch.testing.assert_close(mean["state"][:, 15:23], base["state"][:, 15:23])
    shuffled = _condition_inputs(base, "shuffled_qpos", center)
    order = torch.tensor([1, 0])
    torch.testing.assert_close(
        shuffled["state"][:, 8:15], base["state"][order][:, 8:15]
    )
    torch.testing.assert_close(
        shuffled["state"][:, 23:30], base["state"][order][:, 23:30]
    )
    torch.testing.assert_close(shuffled["state"][:, :8], base["state"][:, :8])
