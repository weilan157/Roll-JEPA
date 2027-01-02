"""Build A2 retained-frame qpos memmaps and qpos-augmented normalization stats.

The collector (see QPOS_COLLECTION.md) writes measured joint qpos for each raw
HDF5 row.  This script selects the rows actually used by the V2 dataset
(``frames.i32``) and writes, per split:

- ``data/robotwin_v2_cache_<split>/qpos_state.f32``: [frames, 14] float32 in
  [left_arm(6), left_gripper_norm(1), right_arm(6), right_gripper_norm(1)] order;
- ``data/robotwin_v2_cache_<split>/robotwin_stats_qpos.json``: original stats
  with 30-D state bounds in the per-arm layout
  [endpose(7), gripper_cmd(1), arm_qpos(6), gripper_qpos(1)] x 2;
- ``data/robotwin_v2_cache_<split>/qpos_meta.json``: source/selection metadata.

Existing caches, actions, frames and images are not modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

QPOS_DIM = 14
QPOS_ORDER = [
    "left_arm_joint1",
    "left_arm_joint2",
    "left_arm_joint3",
    "left_arm_joint4",
    "left_arm_joint5",
    "left_arm_joint6",
    "left_gripper_norm",
    "right_arm_joint1",
    "right_arm_joint2",
    "right_arm_joint3",
    "right_arm_joint4",
    "right_arm_joint5",
    "right_arm_joint6",
    "right_gripper_norm",
]


def _episode_npz_candidates(qpos_root: Path, rel: str) -> list[Path]:
    parts = Path(rel).parts
    task, mode = parts[0], parts[1]
    stem = Path(rel).stem
    return [
        qpos_root / "raw" / task / mode / f"{stem}.npz",
        qpos_root / "raw" / task / mode / "data" / f"{stem}.npz",
        qpos_root / task / mode / f"{stem}.npz",
        qpos_root / task / mode / "data" / f"{stem}.npz",
        qpos_root / "raw" / task / f"{stem}.npz",
        qpos_root / task / f"{stem}.npz",
    ]


def load_episode_qpos(qpos_root: Path, rel: str) -> tuple[np.ndarray, Path]:
    """Load one episode's measured qpos in raw-HDF5-row order."""
    path = next((p for p in _episode_npz_candidates(qpos_root, rel) if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"No qpos npz for {rel} under {qpos_root}; tried "
            + ", ".join(str(p) for p in _episode_npz_candidates(qpos_root, rel)[:2])
        )
    with np.load(path, allow_pickle=False) as data:
        if "qpos" in data:
            qpos = np.asarray(data["qpos"], dtype=np.float32)
        else:
            required = (
                "left_arm",
                "right_arm",
                "left_gripper_norm",
                "right_gripper_norm",
            )
            missing = [key for key in required if key not in data]
            if missing:
                raise KeyError(f"{path} missing qpos fields: {missing}")
            left_arm = np.asarray(data["left_arm"], dtype=np.float32)
            right_arm = np.asarray(data["right_arm"], dtype=np.float32)
            left_grip = np.asarray(data["left_gripper_norm"], dtype=np.float32).reshape(-1)
            right_grip = np.asarray(data["right_gripper_norm"], dtype=np.float32).reshape(-1)
            if left_arm.ndim != 2 or left_arm.shape[1] != 6 or right_arm.shape != left_arm.shape:
                raise ValueError(f"Bad arm qpos shapes in {path}")
            qpos = np.concatenate(
                [
                    left_arm,
                    left_grip[:, None],
                    right_arm,
                    right_grip[:, None],
                ],
                axis=1,
            )
        row_key = "row" if "row" in data else ("row_index" if "row_index" in data else None)
        if row_key is not None:
            rows = np.asarray(data[row_key], dtype=np.int64).reshape(-1)
            if len(rows) == len(qpos) and not np.array_equal(rows, np.arange(len(rows))):
                order = np.argsort(rows)
                qpos = qpos[order]
        if "valid" in data:
            valid = np.asarray(data["valid"], dtype=bool).reshape(-1)
            if len(valid) != len(qpos):
                raise ValueError(f"valid mask length mismatch in {path}")
            if not valid.all():
                bad = np.flatnonzero(~valid)
                raise ValueError(
                    f"{path} has {len(bad)} invalid qpos rows (first: {bad[:5].tolist()})"
                )
    if qpos.ndim != 2 or qpos.shape[1] != QPOS_DIM:
        raise ValueError(f"Expected qpos [T, {QPOS_DIM}] in {path}, got {qpos.shape}")
    if not np.isfinite(qpos).all():
        raise ValueError(f"Non-finite qpos values in {path}")
    return qpos, path


def extend_state_bounds(
    old_min: list[float], old_max: list[float], qpos_min: np.ndarray, qpos_max: np.ndarray
) -> tuple[list[float], list[float]]:
    """Place qpos bounds into the 30-D per-arm state layout."""
    old_min_arr = np.asarray(old_min, dtype=np.float64)
    old_max_arr = np.asarray(old_max, dtype=np.float64)
    if old_min_arr.shape != (16,) or old_max_arr.shape != (16,):
        raise ValueError("Legacy state bounds must be 16-D")
    if qpos_min.shape != (QPOS_DIM,) or qpos_max.shape != (QPOS_DIM,):
        raise ValueError("qpos bounds must be 14-D")
    new_min = np.concatenate(
        [old_min_arr[:8], qpos_min[:7], old_min_arr[8:], qpos_min[7:]]
    )
    new_max = np.concatenate(
        [old_max_arr[:8], qpos_max[:7], old_max_arr[8:], qpos_max[7:]]
    )
    return new_min.tolist(), new_max.tolist()


def build_split(
    split: str,
    *,
    data_root: Path,
    qpos_root: Path,
    cache_prefix: str = "robotwin_v2_cache_",
) -> dict[str, Any]:
    cache_dir = data_root / f"{cache_prefix}{split}"
    index = json.loads((cache_dir / "episodes.json").read_text(encoding="utf-8"))
    frames = np.memmap(cache_dir / "frames.i32", dtype=np.int32, mode="r")
    episodes = index["episodes"]
    expected_frames = sum(int(ep[2]) for ep in episodes)
    if len(frames) != expected_frames:
        raise ValueError(
            f"{split}: frames.i32 has {len(frames)} rows, expected {expected_frames}"
        )
    chunks: list[np.ndarray] = []
    episode_meta: list[dict[str, Any]] = []
    cursor = 0
    digest = hashlib.sha256()
    for ep in episodes:
        rel, task_name, retained = str(ep[0]), int(ep[1]), int(ep[2])
        frame_ids = np.asarray(frames[cursor : cursor + retained], dtype=np.int64)
        cursor += retained
        raw_qpos, source = load_episode_qpos(qpos_root, rel)
        if frame_ids.size and int(frame_ids.max()) >= len(raw_qpos):
            raise ValueError(
                f"{split}: {rel} retained frame {int(frame_ids.max())} exceeds qpos rows "
                f"{len(raw_qpos)}"
            )
        selected = raw_qpos[frame_ids]
        chunks.append(selected)
        digest.update(selected.astype(np.float32).tobytes())
        episode_meta.append(
            {
                "rel": rel,
                "task_id": task_name,
                "retained_frames": retained,
                "raw_rows": int(len(raw_qpos)),
                "source": str(source),
            }
        )
    qpos = np.concatenate(chunks, axis=0).astype(np.float32)
    if qpos.shape != (expected_frames, QPOS_DIM):
        raise ValueError(f"{split}: built qpos shape {qpos.shape}")
    if not np.isfinite(qpos).all():
        raise ValueError(f"{split}: non-finite selected qpos")
    qpos_path = cache_dir / "qpos_state.f32"
    qpos.tofile(qpos_path)

    stats_path = cache_dir / "robotwin_stats.json"
    legacy_stats = json.loads(stats_path.read_text(encoding="utf-8"))["robotwin2"]
    qpos_min = qpos.min(axis=0)
    qpos_max = qpos.max(axis=0)
    state_min, state_max = extend_state_bounds(
        legacy_stats["state"]["min"], legacy_stats["state"]["max"], qpos_min, qpos_max
    )
    stats = dict(legacy_stats)
    stats["state"] = {"min": state_min, "max": state_max}
    stats["qpos"] = {"min": qpos_min.tolist(), "max": qpos_max.tolist()}
    stats["qpos_dim"] = QPOS_DIM
    stats["qpos_order"] = QPOS_ORDER
    stats["qpos_source"] = "measured replay qpos; see QPOS_COLLECTION.md"
    stats["state_layout"] = (
        "per arm: endpose(7), gripper command(1), measured arm qpos(6), "
        "measured gripper norm(1); left then right"
    )
    stats_path_qpos = cache_dir / "robotwin_stats_qpos.json"
    stats_path_qpos.write_text(json.dumps({"robotwin2": stats}, indent=2) + "\n", encoding="utf-8")
    meta = {
        "split": split,
        "frames": expected_frames,
        "episodes": len(episodes),
        "qpos_dim": QPOS_DIM,
        "qpos_order": QPOS_ORDER,
        "qpos_sha256": digest.hexdigest(),
        "qpos_state_path": str(qpos_path.resolve()),
        "stats_path": str(stats_path_qpos.resolve()),
        "qpos_min": qpos_min.tolist(),
        "qpos_max": qpos_max.tolist(),
        "align_note": (
            "source npz arrays are ordered by raw HDF5 rows; frames.i32 selects the cache rows"
        ),
        "cache_dir": str(cache_dir.resolve()),
        "cache_prefix": cache_prefix,
        "episodes_meta": episode_meta,
    }
    (cache_dir / "qpos_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[qpos-cache] {split}: {len(episodes)} episodes, {expected_frames} retained frames, "
        f"qpos {qpos.shape}, sha256 {digest.hexdigest()[:12]}",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--qpos-root", default="data/robotwin_v2_qpos")
    parser.add_argument(
        "--cache-prefix", default="robotwin_v2_cache_",
        help="Cache directory prefix; use robotwin_v2_raw_cache_ for raw-frame caches.",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "blind"])
    args = parser.parse_args()
    data_root = Path(args.data_root)
    qpos_root = Path(args.qpos_root)
    summary = {"splits": {}}
    for split in args.splits:
        summary["splits"][split] = build_split(
            split,
            data_root=data_root,
            qpos_root=qpos_root,
            cache_prefix=args.cache_prefix,
        )
    out = qpos_root / "cache_build_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
