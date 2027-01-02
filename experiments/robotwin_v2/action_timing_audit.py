"""P1.5 action/observation timing audit for Roll-JEPA V2.

Quantifies:
- raw HDF5 rows vs retained cache frames (frames.i32) timing gaps;
- copy-current-state and persistence baselines on the legacy target window
  a_t..a_{t+15} vs the causal next-action window a_{t+1}..a_{t+16};
- both retained-frame and raw-frame windows;
- how far the retained action/next-observation windows are from raw time;
- and how the current A1 previous_action relates to the last executed command.

All numbers are offline baselines on real HDF5/cache data; no model training and
no closed-loop claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .offline_baselines import _normalize, _weighted_l1_per_step

SPLITS = ("train", "val", "blind")
CHUNK = 32
EXEC = 16
GRIPPER_DIMS = [6, 13]


def _load_split(split: str, *, data_root: Path, qpos_root: Path) -> dict[str, Any]:
    cache_dir = data_root / f"robotwin_v2_cache_{split}"
    index = json.loads((cache_dir / "episodes.json").read_text(encoding="utf-8"))
    meta = index["meta"]
    episodes = index["episodes"]
    dataset_dir = Path(meta["dataset_dir"])
    frames = np.memmap(cache_dir / "frames.i32", dtype=np.int32, mode="r")
    vectors = np.memmap(cache_dir / "action_state.f32", dtype=np.float32, mode="r").reshape(-1, 30)
    qpos_ret = np.memmap(cache_dir / "qpos_state.f32", dtype=np.float32, mode="r").reshape(-1, 14)
    episodes_meta = []
    raw_actions, raw_qpos, raw_endpose_cmd = [], [], []
    raw_lengths, retained_lengths = [], []
    target_vs_hdf5_max = 0.0
    cursor = 0
    for ep in episodes:
        rel, task, retained, _, _, _ = ep
        retained = int(retained)
        task = str(rel).split("/")[0]
        scene = str(rel).split("/")[1]
        stem = Path(rel).stem
        hdf5_path = dataset_dir / rel
        with h5py.File(hdf5_path, "r") as handle:
            actions = np.asarray(handle["joint_action/vector"][:], dtype=np.float32)
            left_cmd = np.asarray(handle["endpose/left_gripper"][:], dtype=np.float32).reshape(-1)
            right_cmd = np.asarray(handle["endpose/right_gripper"][:], dtype=np.float32).reshape(-1)
        qpos_path = qpos_root / "raw" / task / scene / f"{stem}.npz"
        with np.load(qpos_path, allow_pickle=False) as q:
            q = {
                "left_arm": np.asarray(q["left_arm"], dtype=np.float32),
                "right_arm": np.asarray(q["right_arm"], dtype=np.float32),
                "left_gripper_norm": np.asarray(q["left_gripper_norm"], dtype=np.float32).reshape(-1),
                "right_gripper_norm": np.asarray(q["right_gripper_norm"], dtype=np.float32).reshape(-1),
                "left_arm_target": np.asarray(q["left_arm_target"], dtype=np.float32),
                "right_arm_target": np.asarray(q["right_arm_target"], dtype=np.float32),
                "left_gripper_cmd": np.asarray(q["left_gripper_cmd"], dtype=np.float32).reshape(-1),
                "right_gripper_cmd": np.asarray(q["right_gripper_cmd"], dtype=np.float32).reshape(-1),
            }
        raw_len = len(actions)
        if len(q["left_arm"]) != raw_len:
            raise ValueError(f"qpos rows != HDF5 rows for {rel}")
        qpos_meas = np.concatenate(
            [
                q["left_arm"],
                q["left_gripper_norm"][:, None],
                q["right_arm"],
                q["right_gripper_norm"][:, None],
            ],
            axis=1,
        ).astype(np.float32)
        raw_actions.append(actions)
        raw_qpos.append(qpos_meas)
        raw_endpose_cmd.append(np.stack([left_cmd, right_cmd], axis=1).astype(np.float32))
        # verify collector's recorded targets agree with HDF5 commands
        q_targets = np.concatenate(
            [
                q["left_arm_target"],
                q["left_gripper_cmd"][:, None],
                q["right_arm_target"],
                q["right_gripper_cmd"][:, None],
            ],
            axis=1,
        )
        target_vs_hdf5_max = max(target_vs_hdf5_max, float(np.abs(q_targets - actions).max()))
        ep_frames = np.asarray(frames[cursor : cursor + retained], dtype=np.int64)
        if ep_frames.size and int(ep_frames.max()) >= raw_len:
            raise ValueError(f"retained frame exceeds raw rows for {rel}")
        episodes_meta.append(
            {
                "rel": str(rel),
                "task": task,
                "raw_rows": raw_len,
                "retained_frames": retained,
                "retained_ids": ep_frames,
                "raw_start": sum(raw_lengths),
                "retained_start": cursor,
            }
        )
        raw_lengths.append(raw_len)
        retained_lengths.append(retained)
        cursor += retained
    raw_actions_arr = np.concatenate(raw_actions, axis=0)
    raw_qpos_arr = np.concatenate(raw_qpos, axis=0)
    raw_cmd_arr = np.concatenate(raw_endpose_cmd, axis=0)
    retained_actions = np.asarray(vectors[:, :14], dtype=np.float32)
    retained_state = np.asarray(vectors[:, 14:], dtype=np.float32)
    retained_endpose_cmd = retained_state[:, [7, 15]]
    ep_end_raw = np.repeat(np.cumsum(raw_lengths), raw_lengths)
    ep_end_ret = np.repeat(np.cumsum(retained_lengths), retained_lengths)
    ep_start_raw = np.repeat(np.concatenate([[0], np.cumsum(raw_lengths)[:-1]]), raw_lengths)
    ep_start_ret = np.repeat(np.concatenate([[0], np.cumsum(retained_lengths)[:-1]]), retained_lengths)
    return {
        "split": split,
        "raw_actions": raw_actions_arr,
        "raw_qpos": raw_qpos_arr,
        "raw_cmd": raw_cmd_arr,
        "raw_end": ep_end_raw,
        "raw_start": ep_start_raw,
        "raw_lengths": raw_lengths,
        "retained_actions": retained_actions,
        "retained_qpos": np.asarray(qpos_ret, dtype=np.float32),
        "retained_cmd": retained_endpose_cmd.astype(np.float32),
        "retained_end": ep_end_ret,
        "retained_start": ep_start_ret,
        "retained_lengths": retained_lengths,
        "episodes_meta": episodes_meta,
        "target_vs_hdf5_max": target_vs_hdf5_max,
    }


def _window_metrics(
    observation_index: np.ndarray,
    *,
    predictor: np.ndarray,
    actions: np.ndarray,
    episode_end: np.ndarray,
    offset: int,
    action_min: np.ndarray,
    action_max: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a per-observation constant 14D predictor against 16-step targets.

    offset=0 -> legacy window a_i..a_{i+15}
    offset=1 -> causal window a_{i+1}..a_{i+16}
    """
    steps = np.arange(EXEC, dtype=np.int64)
    target_indices = observation_index[:, None] + offset + steps[None, :]
    mask = target_indices < episode_end[:, None]
    clamped = np.minimum(target_indices, (episode_end - 1)[:, None])
    target_raw = actions[clamped]  # [N,16,14]
    pred_norm = _normalize(predictor, action_min, action_max).astype(np.float32)
    target_norm = _normalize(target_raw, action_min, action_max).astype(np.float32)
    pred_broadcast = np.broadcast_to(pred_norm[:, None, :], target_norm.shape)
    per_step = _weighted_l1_per_step(pred_broadcast, target_norm)  # [N,16]
    # paired full 16-step windows like the reviewer's copy experiment: i+16<end
    strict = observation_index + EXEC < episode_end
    strict_per_step = per_step[strict]
    strict_first = float(strict_per_step[:, 0].mean()) if len(strict_per_step) else None
    strict_mean16 = float(strict_per_step.mean()) if len(strict_per_step) else None
    # masked exec16 matching metrics.py/detailed_eval (all windows with >=1 valid)
    any_valid = mask.any(axis=1)
    masked = per_step[mask]
    masked_l1 = float(masked.mean()) if masked.size else None
    per_frame_l1 = (per_step * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
    frame_weighted_l1 = float(per_frame_l1[any_valid].mean()) if any_valid.any() else None
    # first-step among windows with first step valid
    first_valid = mask[:, 0]
    first_step = float(per_step[first_valid, 0].mean()) if first_valid.any() else None
    # raw first-step and 16-step MAE on strict windows
    pred_raw = np.broadcast_to(predictor[:, None, :], target_raw.shape)
    abs_err = np.abs(pred_raw - target_raw)
    strict_err = abs_err[strict]
    first_raw_mae = float(strict_err[:, 0, :].mean()) if len(strict_err) else None
    mean16_raw_mae = float(strict_err.mean()) if len(strict_err) else None
    arm_mae = float(strict_err[:, :, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].mean()) if len(strict_err) else None
    grip_mae = float(strict_err[:, :, GRIPPER_DIMS].mean()) if len(strict_err) else None
    return {
        "windows_strict16": int(strict.sum()),
        "windows_any_valid": int(any_valid.sum()),
        "first_step_l1_strict": strict_first,
        "mean16_l1_strict": strict_mean16,
        "first_step_l1_masked": first_step,
        "frame_weighted_exec16_l1": frame_weighted_l1,
        "exec16_l1_masked": masked_l1,
        "first_step_raw_mae_strict": first_raw_mae,
        "mean16_raw_mae_strict": mean16_raw_mae,
        "arm_mae_strict": arm_mae,
        "gripper_mae_strict": grip_mae,
    }


def _evaluate_split(data: dict[str, Any], action_min: np.ndarray, action_max: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for space, prefix in (("retained", "retained"), ("raw", "raw")):
        actions = data[f"{prefix}_actions"]
        qpos = data[f"{prefix}_qpos"]
        end = data[f"{prefix}_end"]
        cmd = data[f"{prefix}_cmd"]
        index = np.arange(len(actions), dtype=np.int64)
        copy_meas = qpos.copy()
        copy_cmd_gripper = qpos.copy()
        copy_cmd_gripper[:, GRIPPER_DIMS] = cmd
        persistence = actions.copy()
        predictors = {
            "copy_measured_state": copy_meas,
            "copy_state_cmd_gripper": copy_cmd_gripper,
            "persistence_current_action": persistence,
        }
        space_result: dict[str, Any] = {}
        for name, predictor in predictors.items():
            space_result[name] = {
                "legacy_offset0_a_t": _window_metrics(
                    index,
                    predictor=predictor,
                    actions=actions,
                    episode_end=end,
                    offset=0,
                    action_min=action_min,
                    action_max=action_max,
                ),
                "causal_offset1_a_t+1": _window_metrics(
                    index,
                    predictor=predictor,
                    actions=actions,
                    episode_end=end,
                    offset=1,
                    action_min=action_min,
                    action_max=action_max,
                ),
            }
        result[space] = space_result
    return result


def _timing_structure(data: dict[str, Any]) -> dict[str, Any]:
    meta = data["episodes_meta"]
    gaps: list[int] = []
    future_gaps: list[int] = []
    action_window_gaps: list[int] = []
    exact32 = 0
    total_future = 0
    for ep in meta:
        ids = ep["retained_ids"]
        raw_len = ep["raw_rows"]
        length = ep["retained_frames"]
        if len(ids) > 1:
            gaps.extend(np.diff(ids).tolist())
        for t in range(length):
            if t + CHUNK < length:
                future_gaps.append(int(ids[t + CHUNK] - ids[t]))
                total_future += 1
                exact32 += int(ids[t + CHUNK] - ids[t] == CHUNK)
            if t + CHUNK - 1 < length:
                action_window_gaps.append(int(ids[t + CHUNK - 1] - ids[t]))
    gaps_arr = np.asarray(gaps, dtype=np.int64)
    future_arr = np.asarray(future_gaps, dtype=np.int64)
    action_arr = np.asarray(action_window_gaps, dtype=np.int64)
    return {
        "episodes": len(meta),
        "raw_rows": int(sum(e["raw_rows"] for e in meta)),
        "retained_frames": int(sum(e["retained_frames"] for e in meta)),
        "retained_fraction": float(sum(e["retained_frames"] for e in meta) / sum(e["raw_rows"] for e in meta)),
        "retained_gap": {
            "mean": float(gaps_arr.mean()),
            "max": int(gaps_arr.max()),
            "distribution": {str(int(k)): int(v) for k, v in zip(*np.unique(gaps_arr, return_counts=True))},
        },
        "current_32step_action_window_raw_gap": {
            "n": int(len(action_arr)),
            "mean": float(action_arr.mean()),
            "p10": float(np.percentile(action_arr, 10)),
            "p50": float(np.percentile(action_arr, 50)),
            "p90": float(np.percentile(action_arr, 90)),
            "min": int(action_arr.min()),
            "max": int(action_arr.max()),
            "eq32_fraction": float((action_arr == CHUNK).mean()),
        },
        "future_obs_t+32_raw_gap": {
            "n": int(len(future_arr)),
            "mean": float(future_arr.mean()),
            "p10": float(np.percentile(future_arr, 10)),
            "p50": float(np.percentile(future_arr, 50)),
            "p90": float(np.percentile(future_arr, 90)),
            "min": int(future_arr.min()),
            "max": int(future_arr.max()),
            "eq32_fraction": float(exact32 / max(1, total_future)),
            "gt32_fraction": float((future_arr > CHUNK).mean()),
        },
        "target_vs_hdf5_action_max_abs_diff": data["target_vs_hdf5_max"],
        "retained_action_gripper_equals_endpose_command_fraction": float(
            (data["retained_actions"][:, [6, 13]] == data["retained_cmd"]).mean()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--qpos-root", default="data/robotwin_v2_qpos")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS))
    parser.add_argument(
        "--output", default="experiments/robotwin_v2/results/mini_ablations/v21/p15/timing_audit.json"
    )
    args = parser.parse_args()
    data_root = Path(args.data_root)
    qpos_root = Path(args.qpos_root)
    stats = json.loads((data_root / "robotwin_v2_cache_train" / "robotwin_stats.json").read_text())["robotwin2"]
    action_min = np.asarray(stats["action"]["min"], dtype=np.float64)
    action_max = np.asarray(stats["action"]["max"], dtype=np.float64)
    payload: dict[str, Any] = {
        "scope": (
            "Offline timing/copy-baseline audit; no model training, no closed-loop claim. "
            "Normalization uses the retained train-split action bounds."
        ),
        "chunk": CHUNK,
        "exec_horizon": EXEC,
        "splits": {},
    }
    for split in args.splits:
        print(f"[timing] loading {split}", flush=True)
        data = _load_split(split, data_root=data_root, qpos_root=qpos_root)
        structure = _timing_structure(data)
        baselines = _evaluate_split(data, action_min, action_max)
        # A1 current history vs actual last executed command on retained frames
        prev_hist = []
        actual_last = []
        hist_valid = 0
        for ep in data["episodes_meta"]:
            start = ep["retained_start"]
            length = ep["retained_frames"]
            for t in range(1, length):
                prev_hist.append(data["retained_actions"][start + t - 1])
                actual_last.append(data["retained_actions"][start + t])
                hist_valid += 1
        prev_arr = np.asarray(prev_hist)
        actual_arr = np.asarray(actual_last)
        diff = np.abs(actual_arr - prev_arr)
        payload["splits"][split] = {
            "structure": structure,
            "baselines": baselines,
            "a1_history_alignment": {
                "definition": "current A1 previous_action = retained action t-1; actual last executed command at retained t is retained action t",
                "retained_rows_compared": int(hist_valid),
                "mean_abs_arm_diff_rad": float(diff[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]].mean()),
                "mean_abs_gripper_diff": float(diff[:, GRIPPER_DIMS].mean()),
                "normalized_weighted_l1_between_them": float(
                    _weighted_l1_per_step(
                        _normalize(prev_arr, action_min, action_max),
                        _normalize(actual_arr, action_min, action_max),
                    ).mean()
                ),
            },
        }
        print(
            f"[timing] {split}: retained gaps mean={structure['retained_gap']['mean']:.3f} "
            f"old-32 raw gap mean={structure['current_32step_action_window_raw_gap']['mean']:.2f}",
            flush=True,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
