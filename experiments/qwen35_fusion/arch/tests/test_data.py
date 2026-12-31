"""CPU tests for the data layer of the complex-task architecture experiments.

Synthetic raw + rendered LIBERO HDF5 fixtures are written under ``tmp_path``;
nothing under ``/home/weiqi/datasets`` is read.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import default_collate

from experiments.qwen35_fusion.arch.build_multiview_data import (
    SCHEMA,
    ConversionError,
    MissingRawSourceError,
    convert_episode,
    convert_suite,
    main,
)
from experiments.qwen35_fusion.arch.data import (
    ArchDataset,
    collate_fn,
    create_arch_dataset,
)
from utils.image_preprocess_roll_jepa import prepare_libero_rgb_uint8

WRIST_CAMERA = "robot0_eye_in_hand"
AGENTVIEW_CAMERA = "agentview"
IMAGE_SIZE = (224, 224)
RAW_IMAGE_SIZE = (128, 128)

# Four rendered episodes across two tasks; the length-1 episode is used to
# check that ArchDataset skips episodes shorter than two frames.
EPISODE_SPECS = (
    {
        "task": "task_alpha",
        "filename": "episode_00000.hdf5",
        "length": 5,
        "rewards": [0, 0, 1, 0, 0],
        "dones": [0, 0, 0, 0, 0],
        "success": False,
    },
    {
        "task": "task_alpha",
        "filename": "episode_00001.hdf5",
        "length": 3,
        "rewards": [0, 0, 0],
        "dones": [0, 0, 1],
        "success": True,
    },
    {
        "task": "task_alpha",
        "filename": "episode_00002.hdf5",
        "length": 1,
        "rewards": [0],
        "dones": [0],
        "success": False,
    },
    {
        "task": "task_beta",
        "filename": "episode_00000.hdf5",
        "length": 4,
        "rewards": [1, 0, 2, 0],
        "dones": [0, 0, 0, 1],
        "success": True,
    },
)

ALPHA0 = ("task_alpha", "episode_00000.hdf5")
ALPHA1 = ("task_alpha", "episode_00001.hdf5")
ALPHA2 = ("task_alpha", "episode_00002.hdf5")
BETA0 = ("task_beta", "episode_00000.hdf5")


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _ensure_group(file: h5py.File, path: str) -> h5py.Group:
    node = file
    for part in path.strip("/").split("/"):
        node = node[part] if part in node else node.create_group(part)
    return node


def _episode_content(ordinal: int, length: int) -> dict[str, np.ndarray]:
    """Deterministic per-episode arrays with distinctive values."""
    base = 1000.0 * ordinal
    steps = np.arange(length, dtype=np.float64)[:, None]
    cols = np.arange(7, dtype=np.float64)[None, :]
    actions = base + 100.0 * steps + cols
    proprio = np.concatenate(
        [base + 100.0 * steps + cols, np.full((length, 1), -7.0)], axis=1
    )
    gripper_qpos = base + steps + np.arange(2, dtype=np.float64)[None, :] * 0.5
    states = base + 50.0 * steps + np.arange(5, dtype=np.float64)[None, :] * 0.25

    wrist = np.empty((length, IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.uint8)
    for t in range(length):
        wrist[t, :, :, 0] = 10 + 20 * ordinal + t
        wrist[t, :, :, 1] = 80 + 20 * ordinal + t
        wrist[t, :, :, 2] = 150 + 20 * ordinal + t

    agent = np.empty((length, RAW_IMAGE_SIZE[1], RAW_IMAGE_SIZE[0], 3), dtype=np.uint8)
    for t in range(length):
        frame = np.full(
            (RAW_IMAGE_SIZE[1], RAW_IMAGE_SIZE[0], 3),
            20 + 10 * ordinal + 3 * t,
            dtype=np.uint8,
        )
        # Top-left red block and bottom-right green block make the 180-degree
        # rotation applied to agentview observable.
        frame[:32, :32] = (200 + ordinal, 40 + 5 * ordinal, 10 + 3 * t)
        frame[-32:, -32:] = (10 + 3 * t, 200 - 5 * ordinal, 40 + 5 * ordinal)
        agent[t] = frame

    return {
        "actions": actions,
        "proprio": proprio,
        "gripper_qpos": gripper_qpos,
        "states": states,
        "wrist": wrist,
        "agent": agent,
    }


def _write_rendered_episode(
    rendered_root: Path,
    task: str,
    filename: str,
    *,
    ordinal: int,
    length: int,
    source_file: Path | str | None = None,
    source_group: str = "/data/demo_0",
    last_state_success: bool = False,
) -> tuple[Path, dict[str, np.ndarray]]:
    content = _episode_content(ordinal, length)
    path = rendered_root / task / "demo_clean" / "data" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.create_dataset("action", data=content["actions"])
        file.create_dataset("proprio", data=content["proprio"])
        file.create_dataset("gripper_qpos", data=content["gripper_qpos"])
        file.create_dataset("states", data=content["states"])
        _ensure_group(file, f"observation/{WRIST_CAMERA}").create_dataset(
            "rgb", data=content["wrist"]
        )
        file.attrs["alignment"] = (
            "observation[t], proprio[t] from states[t] before actions[t]"
        )
        file.attrs["demo_id"] = np.int64(ordinal)
        file.attrs["jpeg_quality"] = np.int64(95)
        file.attrs["last_state_success"] = bool(last_state_success)
        file.attrs["render_resolution"] = np.int64(224)
        file.attrs["schema"] = "pre_action_json_224_jpeg_v1"
        if source_file is not None:
            file.attrs["source_file"] = str(source_file)
            file.attrs["source_group"] = str(source_group)
    return path, content


def _write_raw_episode(
    raw_path: Path,
    group: str,
    *,
    ordinal: int,
    length: int,
    rewards: list[int],
    dones: list[int],
) -> Path:
    content = _episode_content(ordinal, length)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw_path, "w") as file:
        node = _ensure_group(file, group)
        node.create_dataset("obs/agentview_rgb", data=content["agent"])
        node.create_dataset("rewards", data=np.asarray(rewards, dtype=np.uint8))
        node.create_dataset("dones", data=np.asarray(dones, dtype=np.uint8))
        node.create_dataset("actions", data=content["actions"])
        node.create_dataset("states", data=content["states"])
    return raw_path


def _write_minimal_arch_episode(
    path: Path,
    *,
    length: int = 3,
    rewards: list[int] | None = None,
    dones: list[int] | None = None,
    with_proprio: bool = True,
    wrist_size: int = 8,
) -> Path:
    """Write a small ArchDataset-compatible episode (wrist only, 8x8 images)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wrist = np.zeros((length, wrist_size, wrist_size, 3), dtype=np.uint8)
    for t in range(length):
        wrist[t] = np.array([10 + t, 20 + t, 30 + t], dtype=np.uint8)
    with h5py.File(path, "w") as file:
        file.create_dataset(
            "action", data=np.arange(length * 7, dtype=np.float64).reshape(length, 7)
        )
        if with_proprio:
            file.create_dataset(
                "proprio",
                data=np.full((length, 8), 5.0)
                + np.arange(length, dtype=np.float64)[:, None],
            )
        _ensure_group(file, f"observation/{WRIST_CAMERA}").create_dataset(
            "rgb", data=wrist
        )
        if rewards is not None:
            file.create_dataset("rewards", data=np.asarray(rewards, dtype=np.uint8))
        if dones is not None:
            file.create_dataset("dones", data=np.asarray(dones, dtype=np.uint8))
    return path


def _build_suite_fixture(root: Path) -> dict:
    rendered_root = root / "rendered" / "libero_goal_hdf5_224"
    raw_root = root / "raw"
    converted_root = root / "converted" / "libero_goal_multiview_224"
    contents: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    raw_paths: dict[tuple[str, str], Path] = {}
    for ordinal, spec in enumerate(EPISODE_SPECS):
        task = spec["task"]
        filename = spec["filename"]
        raw_path = raw_root / f"{task}_{Path(filename).stem}.hdf5"
        _write_raw_episode(
            raw_path,
            "/data/demo_0",
            ordinal=ordinal,
            length=spec["length"],
            rewards=spec["rewards"],
            dones=spec["dones"],
        )
        _, content = _write_rendered_episode(
            rendered_root,
            task,
            filename,
            ordinal=ordinal,
            length=spec["length"],
            source_file=raw_path,
            source_group="/data/demo_0",
            last_state_success=spec["success"],
        )
        contents[(task, filename)] = content
        raw_paths[(task, filename)] = raw_path
    # A task directory without any demo files must be ignored.
    (rendered_root / "task_empty").mkdir(parents=True, exist_ok=True)
    return {
        "root": root,
        "rendered_root": rendered_root,
        "raw_root": raw_root,
        "converted_root": converted_root,
        "contents": contents,
        "raw_paths": raw_paths,
    }


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    root = tmp_path_factory.mktemp("arch_data_fixture")
    data = _build_suite_fixture(root)
    data["summary"] = convert_suite(data["rendered_root"], data["converted_root"])
    return data


def _arch_dataset(suite: dict, **overrides) -> ArchDataset:
    kwargs = {
        "dataset_dirs": {"libero_goal": str(suite["converted_root"])},
        "task_suites": ["libero_goal"],
        "camera_names": (WRIST_CAMERA,),
        "image_size": IMAGE_SIZE,
        "action_chunk_size": 4,
        "data_mode": "clean",
        "history": 1,
        "use_proprio": True,
        "require_rewards": True,
        "hdf5_cache_size": 4,
        "gamma": 0.9,
    }
    kwargs.update(overrides)
    return ArchDataset(**kwargs)


def _window(anchor: int, history: int, length: int) -> list[int]:
    return [
        int(np.clip(index, 0, length - 1))
        for index in range(anchor - history + 1, anchor + 1)
    ]


def _wrist_rgb(ordinal: int, frame: int) -> np.ndarray:
    return np.array(
        [10 + 20 * ordinal + frame, 80 + 20 * ordinal + frame, 150 + 20 * ordinal + frame],
        dtype=np.uint8,
    )


def _expected_wrist_chw(content: dict[str, np.ndarray], frames: list[int]) -> np.ndarray:
    return np.stack(
        [
            prepare_libero_rgb_uint8(content["wrist"][frame], WRIST_CAMERA, IMAGE_SIZE)
            for frame in frames
        ],
        axis=0,
    )


def _expected_agentview_chw(
    content: dict[str, np.ndarray], frames: list[int]
) -> np.ndarray:
    return np.stack(
        [
            prepare_libero_rgb_uint8(
                content["agent"][frame], AGENTVIEW_CAMERA, IMAGE_SIZE, rotate=True
            )
            for frame in frames
        ],
        axis=0,
    )


# ---------------------------------------------------------------------------
# build_multiview_data tests
# ---------------------------------------------------------------------------


def test_convert_suite_writes_multiview_episodes(suite):
    summary = suite["summary"]
    assert summary["found"] == 4
    assert summary["total"] == 4
    assert summary["task_count"] == 2
    assert summary["converted"] == 4
    assert summary["skipped_existing"] == 0
    assert summary["skipped_missing_raw"] == 0
    assert summary["failed"] == 0
    assert summary["errors"] == []
    assert len(summary["episodes"]) == 4

    for spec in EPISODE_SPECS:
        key = (spec["task"], spec["filename"])
        content = suite["contents"][key]
        length = spec["length"]
        out_path = (
            suite["converted_root"]
            / spec["task"]
            / "demo_clean"
            / "data"
            / spec["filename"]
        )
        assert out_path.is_file()
        with h5py.File(out_path, "r") as file:
            # Rendered arrays are copied verbatim.
            for name, content_key in (
                ("action", "actions"),
                ("proprio", "proprio"),
                ("gripper_qpos", "gripper_qpos"),
                ("states", "states"),
            ):
                stored = file[name][()]
                np.testing.assert_array_equal(stored, content[content_key])
                assert stored.dtype == content[content_key].dtype
            assert set(file["observation"].keys()) == {
                WRIST_CAMERA,
                AGENTVIEW_CAMERA,
            }

            wrist = file[f"observation/{WRIST_CAMERA}/rgb"]
            assert wrist.shape == (length, IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
            assert wrist.dtype == np.uint8
            np.testing.assert_array_equal(wrist[()], content["wrist"])

            agent = file[f"observation/{AGENTVIEW_CAMERA}/rgb"]
            assert agent.shape == (length, IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
            assert agent.dtype == np.uint8
            expected_agent = np.stack(
                [
                    prepare_libero_rgb_uint8(
                        content["agent"][t],
                        AGENTVIEW_CAMERA,
                        IMAGE_SIZE,
                        rotate=True,
                    ).transpose(1, 2, 0)
                    for t in range(length)
                ],
                axis=0,
            )
            np.testing.assert_array_equal(agent[()], expected_agent)

            # Rewards/dones copied from the raw episode.
            np.testing.assert_array_equal(
                file["rewards"][()], np.asarray(spec["rewards"], dtype=np.uint8)
            )
            np.testing.assert_array_equal(
                file["dones"][()], np.asarray(spec["dones"], dtype=np.uint8)
            )

            attrs = dict(file.attrs)
            assert attrs["schema"] == SCHEMA
            assert attrs["source_file"] == str(suite["raw_paths"][key])
            assert attrs["source_group"] == "/data/demo_0"
            assert bool(attrs["last_state_success"]) is spec["success"]

        # Atomic writes leave no temporary files behind.
        assert not list(out_path.parent.glob("*.tmp"))
        assert not list(out_path.parent.glob(".*.tmp"))

    # Agentview is 180-degree rotated relative to the raw frames.
    alpha0 = suite["contents"][ALPHA0]
    with h5py.File(
        suite["converted_root"]
        / "task_alpha"
        / "demo_clean"
        / "data"
        / "episode_00000.hdf5",
        "r",
    ) as file:
        agent = file[f"observation/{AGENTVIEW_CAMERA}/rgb"][()]
    top_left = agent[0, :28, :28]
    bottom_right = agent[0, -28:, -28:]
    # Raw top-left is red and raw bottom-right is green; after the flip the
    # green block is at the top-left and the red block at the bottom-right.
    assert top_left[..., 1].mean() > top_left[..., 0].mean()
    assert bottom_right[..., 0].mean() > bottom_right[..., 1].mean()

    unrotated = prepare_libero_rgb_uint8(
        alpha0["agent"][0], AGENTVIEW_CAMERA, IMAGE_SIZE, rotate=False
    ).transpose(1, 2, 0)
    assert not np.array_equal(unrotated, agent[0])
    assert unrotated[:28, :28, 0].mean() > unrotated[:28, :28, 1].mean()


def test_convert_suite_skips_missing_raw_and_reports_errors(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    rendered_root = tmp_path / "rendered"
    out_root = tmp_path / "out"
    raw_root = tmp_path / "raw"

    good_raw = _write_raw_episode(
        raw_root / "task_ok_demo.hdf5",
        "/data/demo_0",
        ordinal=0,
        length=3,
        rewards=[0, 1, 0],
        dones=[0, 0, 1],
    )
    _write_rendered_episode(
        rendered_root,
        "task_ok",
        "episode_00000.hdf5",
        ordinal=0,
        length=3,
        source_file=good_raw,
        last_state_success=True,
    )
    _write_rendered_episode(
        rendered_root,
        "task_missing_file",
        "episode_00000.hdf5",
        ordinal=1,
        length=3,
        source_file=raw_root / "does_not_exist.hdf5",
    )
    _write_rendered_episode(
        rendered_root,
        "task_missing_attr",
        "episode_00000.hdf5",
        ordinal=1,
        length=3,
        source_file=None,
    )
    _write_raw_episode(
        raw_root / "task_missing_group_demo.hdf5",
        "/data/demo_0",
        ordinal=2,
        length=3,
        rewards=[0, 0, 0],
        dones=[0, 0, 0],
    )
    _write_rendered_episode(
        rendered_root,
        "task_missing_group",
        "episode_00000.hdf5",
        ordinal=2,
        length=3,
        source_file=raw_root / "task_missing_group_demo.hdf5",
        source_group="/data/demo_1",
    )
    mismatch_raw = _write_raw_episode(
        raw_root / "task_mismatch_demo.hdf5",
        "/data/demo_0",
        ordinal=3,
        length=2,
        rewards=[0, 0],
        dones=[0, 0],
    )
    _write_rendered_episode(
        rendered_root,
        "task_mismatch",
        "episode_00000.hdf5",
        ordinal=3,
        length=3,
        source_file=mismatch_raw,
    )

    summary = convert_suite(rendered_root, out_root)
    assert summary["found"] == 5
    assert summary["converted"] == 1
    assert summary["skipped_existing"] == 0
    assert summary["skipped_missing_raw"] == 3
    assert summary["failed"] == 1
    statuses = [error["status"] for error in summary["errors"]]
    assert statuses.count("missing_raw") == 3
    assert statuses.count("failed") == 1
    assert any("skipping" in record.getMessage() for record in caplog.records)

    good_out = out_root / "task_ok" / "demo_clean" / "data" / "episode_00000.hdf5"
    assert good_out.is_file()
    for task in ("task_missing_file", "task_missing_attr", "task_missing_group", "task_mismatch"):
        assert not (
            out_root / task / "demo_clean" / "data" / "episode_00000.hdf5"
        ).exists()
    assert not list(out_root.rglob("*.tmp"))

    # Re-running with --skip-existing leaves the good episode untouched,
    # retries the failures and reports them again.
    mtime_before = good_out.stat().st_mtime_ns
    second = convert_suite(rendered_root, out_root, skip_existing=True)
    assert second["converted"] == 0
    assert second["skipped_existing"] == 1
    assert second["skipped_missing_raw"] == 3
    assert second["failed"] == 1
    assert good_out.stat().st_mtime_ns == mtime_before

    with pytest.raises(ConversionError, match="failed to convert"):
        convert_suite(rendered_root, out_root, skip_existing=True, strict=True)

    rendered_missing_attr = (
        rendered_root / "task_missing_attr" / "demo_clean" / "data" / "episode_00000.hdf5"
    )
    with pytest.raises(MissingRawSourceError, match="source_file"):
        convert_episode(rendered_missing_attr, tmp_path / "unused_attr.hdf5")
    rendered_missing_file = (
        rendered_root / "task_missing_file" / "demo_clean" / "data" / "episode_00000.hdf5"
    )
    with pytest.raises(MissingRawSourceError, match="not found"):
        convert_episode(rendered_missing_file, tmp_path / "unused_file.hdf5")
    rendered_mismatch = (
        rendered_root / "task_mismatch" / "demo_clean" / "data" / "episode_00000.hdf5"
    )
    with pytest.raises(ConversionError, match="length mismatch"):
        convert_episode(rendered_mismatch, tmp_path / "unused_mismatch.hdf5")
    assert not (tmp_path / "unused_attr.hdf5").exists()
    assert not (tmp_path / "unused_file.hdf5").exists()
    assert not (tmp_path / "unused_mismatch.hdf5").exists()


def test_convert_suite_empty_and_missing_dirs(tmp_path):
    with pytest.raises(FileNotFoundError):
        convert_suite(tmp_path / "does_not_exist", tmp_path / "out")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ConversionError, match="No rendered episodes"):
        convert_suite(empty, tmp_path / "out")


def test_convert_suite_with_worker_processes(tmp_path):
    rendered_root = tmp_path / "rendered"
    out_root = tmp_path / "out"
    raw_root = tmp_path / "raw"
    for ordinal in range(2):
        task = f"task_{ordinal}"
        raw = _write_raw_episode(
            raw_root / f"{task}_demo.hdf5",
            "/data/demo_0",
            ordinal=ordinal,
            length=3,
            rewards=[0, 1, 0],
            dones=[0, 0, 1],
        )
        _write_rendered_episode(
            rendered_root,
            task,
            "episode_00000.hdf5",
            ordinal=ordinal,
            length=3,
            source_file=raw,
            last_state_success=True,
        )
    summary = convert_suite(rendered_root, out_root, workers=2)
    assert summary["converted"] == 2
    assert summary["failed"] == 0
    for ordinal in range(2):
        out_path = (
            out_root
            / f"task_{ordinal}"
            / "demo_clean"
            / "data"
            / "episode_00000.hdf5"
        )
        with h5py.File(out_path, "r") as file:
            assert file[f"observation/{AGENTVIEW_CAMERA}/rgb"].shape == (3, 224, 224, 3)
            np.testing.assert_array_equal(
                file["rewards"][()], np.asarray([0, 1, 0], dtype=np.uint8)
            )


def test_cli_main(suite, tmp_path, capsys):
    out_root = tmp_path / "cli_out"
    exit_code = main(
        [
            "--rendered-dir",
            str(suite["rendered_root"]),
            "--out-dir",
            str(out_root),
            "--workers",
            "1",
        ]
    )
    assert exit_code == 0
    output = capsys.readouterr().out
    assert "converted=4" in output
    assert (out_root / "task_alpha" / "demo_clean" / "data" / "episode_00000.hdf5").is_file()

    again = main(
        [
            "--rendered-dir",
            str(suite["rendered_root"]),
            "--out-dir",
            str(out_root),
            "--skip-existing",
        ]
    )
    assert again == 0
    assert "skipped_existing=4" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# ArchDataset tests
# ---------------------------------------------------------------------------


def test_arch_dataset_indexing_and_targets(suite):
    dataset = _arch_dataset(suite)
    try:
        assert len(dataset) == 12
        assert dataset.task_names == ["task_alpha", "task_beta"]
        assert dataset.task_to_id == {"task_alpha": 0, "task_beta": 1}
        # The length-1 episode is skipped; only 3 episodes remain.
        assert [
            (path.name, task_id, length) for path, task_id, length in dataset.episodes
        ] == [
            ("episode_00000.hdf5", 0, 5),
            ("episode_00001.hdf5", 0, 3),
            ("episode_00000.hdf5", 1, 4),
        ]
        assert dataset.episode_ends.tolist() == [5, 8, 12]
        assert dataset.episode_starts.tolist() == [0, 5, 8]

        alpha0 = suite["contents"][ALPHA0]
        beta0 = suite["contents"][BETA0]

        # --- anchor 0 of alpha episode 0: history/future shapes, targets ----
        sample = dataset[0]
        assert sample["anchor"].item() == 0
        assert sample["anchor"].dtype == torch.long
        assert sample["episode_length"].item() == 5
        assert sample["episode_length"].dtype == torch.long
        assert sample["task_id"].item() == 0
        assert sample["task_id"].dtype == torch.long
        assert sample["progress"].item() == pytest.approx(0.0)
        assert sample["progress"].dtype == torch.float32
        assert sample["return_to_go"].item() == pytest.approx(0.81)
        assert sample["return_to_go"].dtype == torch.float32
        assert sample["success_to_go"].item() == 1.0
        assert sample["success_to_go"].dtype == torch.float32
        assert sample["future_observation_mask"].item() is True
        assert sample["future_observation_mask"].dtype == torch.bool

        assert sample["pixel_values"].shape == (1, 1, 3, 224, 224)
        assert sample["pixel_values"].dtype == torch.uint8
        assert sample["future_pixel_values"].shape == (1, 1, 3, 224, 224)
        assert sample["future_pixel_values"].dtype == torch.uint8
        assert sample["state"].shape == (1, 7)
        assert sample["state"].dtype == torch.float32
        assert sample["future_state"].shape == (1, 7)
        assert sample["future_state"].dtype == torch.float32
        np.testing.assert_allclose(
            sample["state"][0].numpy(), alpha0["proprio"][0, :7].astype(np.float32)
        )
        # future anchor = min(0 + 4, 4) = 4
        np.testing.assert_allclose(
            sample["future_state"][0].numpy(), alpha0["proprio"][4, :7].astype(np.float32)
        )
        np.testing.assert_array_equal(
            sample["pixel_values"][0, 0].numpy(), _expected_wrist_chw(alpha0, [0])[0]
        )
        np.testing.assert_array_equal(
            sample["future_pixel_values"][0, 0].numpy(),
            _expected_wrist_chw(alpha0, [4])[0],
        )
        assert sample["action_sequence"].shape == (4, 7)
        assert sample["action_sequence"].dtype == torch.float32
        assert sample["action_mask"].dtype == torch.bool
        assert sample["next_action_sequence"].shape == (4, 7)
        assert sample["next_action_sequence"].dtype == torch.float32
        assert sample["next_action_mask"].dtype == torch.bool
        assert sample["action_mask"].tolist() == [True, True, True, True]
        # next actions start at anchor + chunk = 4: only frame 4 exists.
        assert sample["next_action_mask"].tolist() == [True, False, False, False]
        expected_next = np.zeros((4, 7), dtype=np.float32)
        expected_next[0] = alpha0["actions"][4].astype(np.float32)
        np.testing.assert_allclose(sample["next_action_sequence"].numpy(), expected_next)
        expected_actions = alpha0["actions"][:4].astype(np.float32)
        np.testing.assert_allclose(
            sample["action_sequence"].numpy(), expected_actions
        )

        # --- anchor 2 of alpha episode 0: reward at t=2, future anchor 4 ----
        sample = dataset[2]
        assert sample["anchor"].item() == 2
        assert sample["progress"].item() == pytest.approx(0.5)
        assert sample["return_to_go"].item() == pytest.approx(1.0)
        assert sample["success_to_go"].item() == 1.0
        assert sample["future_observation_mask"].item() is False
        np.testing.assert_allclose(
            sample["future_state"][0].numpy(), alpha0["proprio"][4, :7].astype(np.float32)
        )
        assert sample["action_mask"].tolist() == [True, True, True, False]
        expected = np.zeros((4, 7), dtype=np.float32)
        expected[:3] = alpha0["actions"][2:5].astype(np.float32)
        np.testing.assert_allclose(sample["action_sequence"].numpy(), expected)

        # --- anchor 3: no future reward left, no success from here ----------
        sample = dataset[3]
        assert sample["anchor"].item() == 3
        assert sample["progress"].item() == pytest.approx(0.75)
        assert sample["return_to_go"].item() == pytest.approx(0.0)
        assert sample["success_to_go"].item() == 0.0
        assert sample["future_observation_mask"].item() is False
        assert sample["action_mask"].tolist() == [True, True, False, False]
        expected = np.zeros((4, 7), dtype=np.float32)
        expected[:2] = alpha0["actions"][3:5].astype(np.float32)
        np.testing.assert_allclose(sample["action_sequence"].numpy(), expected)
        assert sample["next_action_mask"].tolist() == [False, False, False, False]
        np.testing.assert_allclose(
            sample["next_action_sequence"].numpy(), np.zeros((4, 7), dtype=np.float32)
        )

        # --- last frame: progress 1, chunk mostly masked ---------------------
        sample = dataset[4]
        assert sample["progress"].item() == pytest.approx(1.0)
        assert sample["return_to_go"].item() == pytest.approx(0.0)
        assert sample["success_to_go"].item() == 0.0
        assert sample["action_mask"].tolist() == [True, False, False, False]
        expected = np.zeros((4, 7), dtype=np.float32)
        expected[0] = alpha0["actions"][4].astype(np.float32)
        np.testing.assert_allclose(sample["action_sequence"].numpy(), expected)

        # --- alpha episode 1 (length 3): success comes from dones[2] ---------
        sample = dataset[5]
        assert sample["anchor"].item() == 0
        assert sample["episode_length"].item() == 3
        assert sample["task_id"].item() == 0
        assert sample["progress"].item() == pytest.approx(0.0)
        assert sample["return_to_go"].item() == pytest.approx(0.0)
        assert sample["success_to_go"].item() == 1.0
        assert sample["future_observation_mask"].item() is False
        alpha1 = suite["contents"][ALPHA1]
        np.testing.assert_allclose(
            sample["future_state"][0].numpy(), alpha1["proprio"][2, :7].astype(np.float32)
        )
        assert sample["action_mask"].tolist() == [True, True, True, False]
        assert sample["next_action_mask"].tolist() == [False, False, False, False]

        sample = dataset[7]
        assert sample["anchor"].item() == 2
        assert sample["progress"].item() == pytest.approx(1.0)
        assert sample["success_to_go"].item() == 1.0
        assert sample["action_mask"].tolist() == [True, False, False, False]

        # --- beta episode (length 4): rewards [1, 0, 2, 0], dones[3]=1 --------
        sample = dataset[8]
        assert sample["task_id"].item() == 1
        assert sample["anchor"].item() == 0
        assert sample["episode_length"].item() == 4
        assert sample["progress"].item() == pytest.approx(0.0)
        assert sample["return_to_go"].item() == pytest.approx(2.62)
        assert sample["success_to_go"].item() == 1.0
        assert sample["future_observation_mask"].item() is False
        assert sample["action_mask"].tolist() == [True, True, True, True]
        assert sample["next_action_mask"].tolist() == [False, False, False, False]
        np.testing.assert_allclose(
            sample["action_sequence"].numpy(), beta0["actions"][:4].astype(np.float32)
        )
        np.testing.assert_allclose(
            sample["future_state"][0].numpy(), beta0["proprio"][3, :7].astype(np.float32)
        )

        sample = dataset[9]
        assert sample["task_id"].item() == 1
        assert sample["anchor"].item() == 1
        assert sample["progress"].item() == pytest.approx(1.0 / 3.0)
        assert sample["return_to_go"].item() == pytest.approx(1.8)
        assert sample["success_to_go"].item() == 1.0
        assert sample["action_mask"].tolist() == [True, True, True, False]

        sample = dataset[10]
        assert sample["anchor"].item() == 2
        assert sample["progress"].item() == pytest.approx(2.0 / 3.0)
        assert sample["return_to_go"].item() == pytest.approx(2.0)
        assert sample["success_to_go"].item() == 1.0
        assert sample["action_mask"].tolist() == [True, True, False, False]

        sample = dataset[11]
        assert sample["anchor"].item() == 3
        assert sample["progress"].item() == pytest.approx(1.0)
        assert sample["return_to_go"].item() == pytest.approx(0.0)
        assert sample["success_to_go"].item() == 1.0
        assert sample["action_mask"].tolist() == [True, False, False, False]

        # Negative indexing and out-of-range handling.
        assert torch.equal(dataset[-1]["anchor"], dataset[11]["anchor"])
        assert torch.equal(dataset[-1]["task_id"], dataset[11]["task_id"])
        with pytest.raises(IndexError):
            _ = dataset[12]
        with pytest.raises(IndexError):
            _ = dataset[-13]
    finally:
        dataset.close()


def test_history_frames_order_and_clipping(suite):
    dataset = _arch_dataset(suite, history=3, action_chunk_size=2)
    try:
        alpha0 = suite["contents"][ALPHA0]
        for anchor in range(5):
            sample = dataset[anchor]
            future_anchor = min(anchor + 2, 4)
            assert sample["anchor"].item() == anchor
            assert sample["future_observation_mask"].item() is (anchor + 2 < 5)

            pv = sample["pixel_values"]
            assert pv.shape == (3, 1, 3, 224, 224)
            frames = _window(anchor, 3, 5)
            for slot, frame in enumerate(frames):
                expected_rgb = np.broadcast_to(
                    _wrist_rgb(0, frame)[:, None, None], pv[slot, 0].shape
                )
                np.testing.assert_array_equal(pv[slot, 0].numpy(), expected_rgb)
            np.testing.assert_array_equal(
                pv.numpy(), _expected_wrist_chw(alpha0, frames)[:, None]
            )

            fpv = sample["future_pixel_values"]
            assert fpv.shape == (3, 1, 3, 224, 224)
            future_frames = _window(future_anchor, 3, 5)
            np.testing.assert_array_equal(
                fpv.numpy(), _expected_wrist_chw(alpha0, future_frames)[:, None]
            )
            np.testing.assert_allclose(
                sample["future_state"][0].numpy(),
                alpha0["proprio"][future_anchor, :7].astype(np.float32),
            )

        # Explicit clipping expectations for the first alpha episode.
        assert [
            [int(_wrist_rgb(0, frame)[0]) for frame in _window(anchor, 3, 5)]
            for anchor in range(5)
        ] == [
            [10, 10, 10],
            [10, 10, 11],
            [10, 11, 12],
            [11, 12, 13],
            [12, 13, 14],
        ]
        assert [dataset[anchor]["future_observation_mask"].item() for anchor in range(5)] == [
            True,
            True,
            True,
            False,
            False,
        ]

        # Beta episode has ordinal 3 (wrist channels 70/140/210 + frame) and
        # length 4; its future history window clips at both ends.
        beta0 = suite["contents"][BETA0]
        for offset, anchor in enumerate(range(4)):
            index = 8 + offset
            sample = dataset[index]
            future_anchor = min(anchor + 2, 3)
            frames = _window(anchor, 3, 4)
            future_frames = _window(future_anchor, 3, 4)
            np.testing.assert_array_equal(
                sample["pixel_values"][:, 0].numpy(),
                _expected_wrist_chw(beta0, frames),
            )
            np.testing.assert_array_equal(
                sample["future_pixel_values"][:, 0].numpy(),
                _expected_wrist_chw(beta0, future_frames),
            )
            assert sample["future_observation_mask"].item() is (anchor + 2 < 4)
            np.testing.assert_array_equal(
                sample["pixel_values"][:, 0, :, 0, 0].numpy(),
                np.stack([_wrist_rgb(3, frame) for frame in frames]),
            )
        # 8 -> window [0,0,0], 9 -> [0,0,1], 10 -> [0,1,2], 11 -> [1,2,3].
        assert [
            dataset[8 + offset]["pixel_values"][:, 0, :, 0, 0].numpy().tolist()
            for offset in range(4)
        ] == [
            [_wrist_rgb(3, frame).tolist() for frame in frames]
            for frames in ([0, 0, 0], [0, 0, 1], [0, 1, 2], [1, 2, 3])
        ]
    finally:
        dataset.close()


def test_both_cameras_and_agentview_orientation(suite):
    dataset = _arch_dataset(
        suite,
        camera_names=(WRIST_CAMERA, AGENTVIEW_CAMERA),
        history=2,
        action_chunk_size=3,
    )
    try:
        alpha0 = suite["contents"][ALPHA0]
        sample = dataset[1]  # anchor 1, length 5
        pv = sample["pixel_values"]
        assert pv.shape == (2, 2, 3, 224, 224)
        assert pv.dtype == torch.uint8
        frames = _window(1, 2, 5)
        expected = np.stack(
            [
                _expected_wrist_chw(alpha0, frames),
                _expected_agentview_chw(alpha0, frames),
            ],
            axis=1,
        )
        np.testing.assert_array_equal(pv.numpy(), expected)

        # future anchor = min(1 + 3, 4) = 4; future history = [3, 4]
        assert sample["future_observation_mask"].item() is True
        future_frames = _window(4, 2, 5)
        assert future_frames == [3, 4]
        expected_future = np.stack(
            [
                _expected_wrist_chw(alpha0, future_frames),
                _expected_agentview_chw(alpha0, future_frames),
            ],
            axis=1,
        )
        np.testing.assert_array_equal(
            sample["future_pixel_values"].numpy(), expected_future
        )

        # The agentview camera in the dataset matches the rotated raw frames,
        # not the unrotated raw arrays.
        unrotated = prepare_libero_rgb_uint8(
            alpha0["agent"][0], AGENTVIEW_CAMERA, IMAGE_SIZE, rotate=False
        )
        assert not np.array_equal(pv[0, 1].numpy(), unrotated)
        assert np.array_equal(
            pv[0, 1].numpy(),
            prepare_libero_rgb_uint8(
                alpha0["agent"][0], AGENTVIEW_CAMERA, IMAGE_SIZE, rotate=True
            ),
        )
    finally:
        dataset.close()

    swapped = _arch_dataset(
        suite,
        camera_names=(AGENTVIEW_CAMERA, WRIST_CAMERA),
        history=1,
        action_chunk_size=2,
    )
    try:
        sample = swapped[1]
        assert sample["pixel_values"].shape == (1, 2, 3, 224, 224)
        alpha0 = suite["contents"][ALPHA0]
        # Camera axis follows camera_names order.
        assert np.array_equal(
            sample["pixel_values"][0, 0].numpy(),
            prepare_libero_rgb_uint8(
                alpha0["agent"][1], AGENTVIEW_CAMERA, IMAGE_SIZE, rotate=True
            ),
        )
        assert np.array_equal(
            sample["pixel_values"][0, 1].numpy(),
            prepare_libero_rgb_uint8(
                alpha0["wrist"][1], WRIST_CAMERA, IMAGE_SIZE
            ),
        )
    finally:
        swapped.close()


def test_rendered_suite_support_and_require_rewards(suite):
    rendered = suite["rendered_root"]
    with pytest.raises(ValueError, match="require_rewards"):
        ArchDataset(
            {"libero_goal": str(rendered)},
            ["libero_goal"],
            camera_names=(WRIST_CAMERA,),
            action_chunk_size=2,
            require_rewards=True,
        )
    with pytest.raises(ValueError, match="agentview"):
        ArchDataset(
            {"libero_goal": str(rendered)},
            ["libero_goal"],
            camera_names=(WRIST_CAMERA, AGENTVIEW_CAMERA),
            action_chunk_size=2,
            require_rewards=False,
        )

    dataset = ArchDataset(
        {"libero_goal": str(rendered)},
        ["libero_goal"],
        camera_names=(WRIST_CAMERA,),
        image_size=IMAGE_SIZE,
        action_chunk_size=2,
        history=2,
        require_rewards=False,
    )
    try:
        assert len(dataset) == 12
        assert dataset.task_names == ["task_alpha", "task_beta"]
        sample = dataset[1]  # alpha episode 0, anchor 1
        assert sample["anchor"].item() == 1
        assert sample["episode_length"].item() == 5
        assert sample["return_to_go"].item() == 0.0
        assert sample["success_to_go"].item() == 0.0
        # 1 + 2 < 5 -> future observation is valid.
        assert sample["future_observation_mask"].item() is True
        alpha0 = suite["contents"][ALPHA0]
        frames = _window(1, 2, 5)
        np.testing.assert_array_equal(
            sample["pixel_values"][:, 0].numpy(), _expected_wrist_chw(alpha0, frames)
        )
        np.testing.assert_array_equal(
            sample["pixel_values"][:, 0, :, 0, 0].numpy(),
            np.stack([_wrist_rgb(0, frame) for frame in frames]),
        )
        np.testing.assert_allclose(
            sample["state"][0].numpy(), alpha0["proprio"][1, :7].astype(np.float32)
        )
    finally:
        dataset.close()


def test_rewards_and_dones_fallbacks(tmp_path):
    # Rewards present, dones absent (require_rewards=True is satisfied).
    suite_rewards = tmp_path / "suite_rewards"
    _write_minimal_arch_episode(
        suite_rewards / "task_x" / "demo_clean" / "data" / "episode_00000.hdf5",
        length=3,
        rewards=[0, 1, 0],
        dones=None,
    )
    dataset = ArchDataset(
        {"suite": str(suite_rewards)},
        ["suite"],
        camera_names=(WRIST_CAMERA,),
        image_size=(8, 8),
        action_chunk_size=2,
        require_rewards=True,
    )
    try:
        assert len(dataset) == 3
        sample0 = dataset[0]
        assert sample0["return_to_go"].item() == pytest.approx(0.9)
        assert sample0["success_to_go"].item() == 1.0
        sample1 = dataset[1]
        assert sample1["return_to_go"].item() == pytest.approx(1.0)
        assert sample1["success_to_go"].item() == 1.0
        sample2 = dataset[2]
        assert sample2["return_to_go"].item() == pytest.approx(0.0)
        assert sample2["success_to_go"].item() == 0.0
        assert sample0["pixel_values"].shape == (1, 1, 3, 8, 8)
        assert sample0["action_sequence"].shape == (2, 7)
    finally:
        dataset.close()

    # Dones present, rewards absent: require_rewards=True must fail clearly.
    suite_dones = tmp_path / "suite_dones"
    _write_minimal_arch_episode(
        suite_dones / "task_x" / "demo_clean" / "data" / "episode_00000.hdf5",
        length=3,
        rewards=None,
        dones=[0, 1, 0],
    )
    with pytest.raises(ValueError, match="rewards"):
        ArchDataset(
            {"suite": str(suite_dones)},
            ["suite"],
            camera_names=(WRIST_CAMERA,),
            image_size=(8, 8),
            action_chunk_size=2,
            require_rewards=True,
        )
    dataset = ArchDataset(
        {"suite": str(suite_dones)},
        ["suite"],
        camera_names=(WRIST_CAMERA,),
        image_size=(8, 8),
        action_chunk_size=2,
        require_rewards=False,
    )
    try:
        assert dataset[0]["return_to_go"].item() == 0.0
        assert dataset[0]["success_to_go"].item() == 1.0  # dones[1] is in dones[0:]
        assert dataset[1]["success_to_go"].item() == 1.0
        assert dataset[2]["success_to_go"].item() == 0.0
        assert dataset[2]["return_to_go"].item() == 0.0
    finally:
        dataset.close()

    # Neither rewards nor dones: only allowed with require_rewards=False.
    suite_plain = tmp_path / "suite_plain"
    _write_minimal_arch_episode(
        suite_plain / "task_x" / "demo_clean" / "data" / "episode_00000.hdf5",
        length=3,
        rewards=None,
        dones=None,
        with_proprio=False,
    )
    with pytest.raises(ValueError, match="rewards"):
        ArchDataset(
            {"suite": str(suite_plain)},
            ["suite"],
            camera_names=(WRIST_CAMERA,),
            image_size=(8, 8),
            action_chunk_size=2,
            require_rewards=True,
        )
    with pytest.raises(ValueError, match="proprio"):
        ArchDataset(
            {"suite": str(suite_plain)},
            ["suite"],
            camera_names=(WRIST_CAMERA,),
            image_size=(8, 8),
            action_chunk_size=2,
            require_rewards=False,
        )
    dataset = ArchDataset(
        {"suite": str(suite_plain)},
        ["suite"],
        camera_names=(WRIST_CAMERA,),
        image_size=(8, 8),
        action_chunk_size=2,
        use_proprio=False,
        require_rewards=False,
    )
    try:
        sample = dataset[0]
        assert "state" not in sample
        assert "future_state" not in sample
        assert sample["return_to_go"].item() == 0.0
        assert sample["success_to_go"].item() == 0.0
        assert sample["pixel_values"].shape == (1, 1, 3, 8, 8)
        assert sample["action_mask"].tolist() == [True, True]
        assert sample["next_action_mask"].tolist() == [True, False]
    finally:
        dataset.close()


def test_cache_close_and_negative_indexing(suite):
    dataset = _arch_dataset(suite, hdf5_cache_size=1, action_chunk_size=2)
    try:
        for index in (0, 5, 8, 11, 3):
            sample = dataset[index]
            assert sample["anchor"].item() >= 0
            assert len(dataset.file_cache) <= 1
        dataset.close()
        assert len(dataset.file_cache) == 0
        # The dataset must still be usable after close().
        sample = dataset[0]
        assert sample["anchor"].item() == 0
        assert len(dataset.file_cache) == 1
        dataset.close()
        dataset.close()  # idempotent
        assert len(dataset.file_cache) == 0
    finally:
        dataset.close()

    uncached = _arch_dataset(suite, hdf5_cache_size=0, action_chunk_size=2)
    try:
        sample = uncached[8]
        assert sample["task_id"].item() == 1
        assert sample["anchor"].item() == 0
        assert len(uncached.file_cache) == 0
        assert torch.equal(uncached[-1]["anchor"], uncached[11]["anchor"])
    finally:
        uncached.close()


def test_collate_fn_batches(suite):
    assert collate_fn is default_collate
    dataset = _arch_dataset(suite, history=2, action_chunk_size=3)
    try:
        batch = collate_fn([dataset[0], dataset[1], dataset[8]])
        assert batch["pixel_values"].shape == (3, 2, 1, 3, 224, 224)
        assert batch["pixel_values"].dtype == torch.uint8
        assert batch["future_pixel_values"].shape == (3, 2, 1, 3, 224, 224)
        assert batch["state"].shape == (3, 1, 7)
        assert batch["future_state"].shape == (3, 1, 7)
        assert batch["action_sequence"].shape == (3, 3, 7)
        assert batch["action_mask"].shape == (3, 3)
        assert batch["action_mask"].dtype == torch.bool
        assert batch["next_action_sequence"].shape == (3, 3, 7)
        assert batch["next_action_mask"].shape == (3, 3)
        assert batch["future_observation_mask"].shape == (3,)
        assert batch["future_observation_mask"].dtype == torch.bool
        assert batch["task_id"].tolist() == [0, 0, 1]
        assert batch["anchor"].tolist() == [0, 1, 0]
        assert batch["episode_length"].tolist() == [5, 5, 4]
        assert batch["return_to_go"].shape == (3,)
        assert batch["success_to_go"].shape == (3,)
        assert batch["progress"].shape == (3,)
        assert batch["progress"].dtype == torch.float32
    finally:
        dataset.close()


def test_multiple_task_suites_and_duplicate_detection(suite):
    second_suite = suite["root"] / "second_suite"
    second_suite.mkdir(exist_ok=True)
    link = second_suite / "task_zulu"
    if not link.exists():
        link.symlink_to(suite["converted_root"] / "task_beta", target_is_directory=True)
    dataset = ArchDataset(
        {
            "first": str(suite["converted_root"]),
            "second": str(second_suite),
        },
        ["first", "second"],
        camera_names=(WRIST_CAMERA,),
        action_chunk_size=2,
    )
    try:
        assert dataset.task_names == ["task_alpha", "task_beta", "task_zulu"]
        assert dataset.task_to_id == {
            "task_alpha": 0,
            "task_beta": 1,
            "task_zulu": 2,
        }
        assert len(dataset) == 16
        assert dataset[11]["task_id"].item() == 1
        sample = dataset[12]
        assert sample["task_id"].item() == 2
        assert sample["anchor"].item() == 0
        assert sample["episode_length"].item() == 4
        assert sample["return_to_go"].item() == pytest.approx(2.62)
        assert dataset.episode_ends.tolist() == [5, 8, 12, 16]
    finally:
        dataset.close()

    with pytest.raises(ValueError, match="Duplicate task name"):
        ArchDataset(
            {
                "first": str(suite["converted_root"]),
                "second": str(suite["converted_root"]),
            },
            ["first", "second"],
            camera_names=(WRIST_CAMERA,),
        )


def test_data_mode_selection(suite, tmp_path):
    mode_root = tmp_path / "mode_suite"
    clean_dir = mode_root / "task_mode" / "demo_clean" / "data"
    other_dir = mode_root / "task_mode" / "demo_other" / "data"
    clean_dir.mkdir(parents=True)
    other_dir.mkdir(parents=True)
    alpha_dir = suite["converted_root"] / "task_alpha" / "demo_clean" / "data"
    beta_dir = suite["converted_root"] / "task_beta" / "demo_clean" / "data"
    os.symlink(alpha_dir / "episode_00000.hdf5", clean_dir / "episode_00000.hdf5")
    os.symlink(alpha_dir / "episode_00001.hdf5", clean_dir / "episode_00001.hdf5")
    os.symlink(beta_dir / "episode_00000.hdf5", other_dir / "episode_00000.hdf5")

    clean = ArchDataset(
        {"s": str(mode_root)},
        ["s"],
        camera_names=(WRIST_CAMERA,),
        action_chunk_size=2,
        data_mode="clean",
    )
    try:
        assert len(clean) == 8
        assert [length for _, _, length in clean.episodes] == [5, 3]
    finally:
        clean.close()
    other = ArchDataset(
        {"s": str(mode_root)},
        ["s"],
        camera_names=(WRIST_CAMERA,),
        action_chunk_size=2,
        data_mode="other",
    )
    try:
        assert len(other) == 4
        assert [length for _, _, length in other.episodes] == [4]
    finally:
        other.close()
    with pytest.raises(ValueError, match="No episodes found"):
        ArchDataset(
            {"s": str(mode_root)},
            ["s"],
            camera_names=(WRIST_CAMERA,),
            data_mode="missing",
        )


def test_create_arch_dataset_from_omegaconf(suite):
    config = OmegaConf.create(
        {
            "common": {"action_dim": 7, "state_dim": 7, "action_chunk_size": 2},
            "dataset": {
                "task_suites": ["libero_goal"],
                "dataset_dirs": {"libero_goal": str(suite["converted_root"])},
                "camera_names": [WRIST_CAMERA, AGENTVIEW_CAMERA],
                "image_size": [224, 224],
                "data_mode": "clean",
            },
            "model": {"use_proprio": False},
            "system": {"hdf5_cache_size": 2},
        }
    )
    dataset = create_arch_dataset(config, history=2, require_rewards=True)
    try:
        assert isinstance(dataset, ArchDataset)
        assert len(dataset) == 12
        assert dataset.history == 2
        assert dataset.action_chunk_size == 2
        assert dataset.camera_names == (WRIST_CAMERA, AGENTVIEW_CAMERA)
        assert dataset.image_size == (224, 224)
        assert dataset.data_mode == "clean"
        assert dataset.use_proprio is False
        assert dataset.require_rewards is True
        assert dataset.hdf5_cache_size == 2
        assert dataset.gamma == pytest.approx(0.9)
        assert dataset.task_names == ["task_alpha", "task_beta"]
        sample = dataset[0]
        assert "state" not in sample
        assert "future_state" not in sample
        assert sample["pixel_values"].shape == (2, 2, 3, 224, 224)
        assert sample["action_sequence"].shape == (2, 7)
        assert sample["return_to_go"].item() == pytest.approx(0.81)

        wrist_only = create_arch_dataset(
            config, history=1, camera_names=(WRIST_CAMERA,)
        )
        try:
            assert wrist_only.camera_names == (WRIST_CAMERA,)
            assert wrist_only[0]["pixel_values"].shape == (1, 1, 3, 224, 224)
        finally:
            wrist_only.close()

        custom_gamma = create_arch_dataset(config, history=1, gamma=0.5)
        try:
            assert custom_gamma.gamma == pytest.approx(0.5)
            assert custom_gamma[0]["return_to_go"].item() == pytest.approx(0.25)
        finally:
            custom_gamma.close()

        config.dataset.gamma = 0.25
        config_gamma = create_arch_dataset(config)
        try:
            assert config_gamma.gamma == pytest.approx(0.25)
        finally:
            config_gamma.close()
    finally:
        dataset.close()


def test_create_arch_dataset_rendered_without_rewards(suite):
    config = OmegaConf.create(
        {
            "common": {"action_chunk_size": 2},
            "dataset": {
                "task_suites": ["libero_goal"],
                "dataset_dirs": {"libero_goal": str(suite["rendered_root"])},
                "camera_names": [WRIST_CAMERA],
                "image_size": [224, 224],
                "data_mode": "clean",
            },
            "model": {"use_proprio": True},
            "system": {"hdf5_cache_size": 1},
        }
    )
    with pytest.raises(ValueError, match="require_rewards"):
        create_arch_dataset(config)
    dataset = create_arch_dataset(config, history=2, require_rewards=False)
    try:
        assert len(dataset) == 12
        sample = dataset[1]
        assert sample["return_to_go"].item() == 0.0
        assert sample["success_to_go"].item() == 0.0
        assert sample["state"].shape == (1, 7)
        assert sample["pixel_values"].shape == (2, 1, 3, 224, 224)
    finally:
        dataset.close()
