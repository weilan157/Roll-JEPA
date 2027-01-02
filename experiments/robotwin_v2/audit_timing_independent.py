#!/usr/bin/env python
"""Independent P1.5 data-timing audit for Roll-JEPA V2.

Read-only on /home/weiqi/Roll-JEPA (repo, data, caches).  Writes only to
/home/weiqi/robotwin_work/timing_audit_independent.json.

Definitions used throughout:
  * raw row k: one HDF5 observation frame.  HDF5 joint_action/vector[k] is the
    drive target at that frame; the measured state (endpose and replayed qpos)
    after applying that command is aligned at offset 0 (row k).
  * retained row r: cache frame selected by frames.i32; its raw row is f_r.
  * state s_t is therefore *post* command a_t; the next command is a_{t+1}.
  * "legacy" chunk = a_t..a_{t+H-1}; "causal" chunk = a_{t+1}..a_{t+H}.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

ROOT = Path("/home/weiqi/Roll-JEPA")
DATA = ROOT / "data"
QPOS_ROOT = DATA / "robotwin_v2_qpos"
OUT = Path("/home/weiqi/robotwin_work/timing_audit_independent.json")
SPLITS = ("train", "val", "blind")
CHUNK = 32
EXEC = 16
ARM = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12], dtype=np.int64)
GRIP = np.array([6, 13], dtype=np.int64)
WEIGHTS = np.ones(14, dtype=np.float64)
WEIGHTS[GRIP] = 0.2
WSUM = float(WEIGHTS.sum())

PILOTS = {
    ("click_bell", "episode0"),
    ("click_bell", "episode1"),
    ("click_bell", "episode2"),
    ("handover_block", "episode0"),
    ("place_a2b_left", "episode0"),
}


def normalize(values: np.ndarray, amin: np.ndarray, amax: np.ndarray) -> np.ndarray:
    return 2.0 * (values - amin) / np.maximum(amax - amin, 1e-6) - 1.0


def weighted_l1(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    return (np.abs(pred - target) * WEIGHTS).sum(-1) / WSUM


def retained_frames(actions: np.ndarray) -> np.ndarray:
    still = np.max(np.abs(np.diff(actions.astype(np.float64), axis=0)), axis=1) < 1e-6
    keep = np.ones(len(actions), dtype=bool)
    keep[1:-1] = ~(still[:-1] & still[1:])
    return np.flatnonzero(keep)


def percentiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "min": float(values.min()),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p50": float(np.percentile(values, 50)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(values.max()),
    }


def load_split(split: str) -> dict[str, Any]:
    cache_dir = DATA / f"robotwin_v2_cache_{split}"
    index = json.loads((cache_dir / "episodes.json").read_text(encoding="utf-8"))
    dataset_dir = Path(index["meta"]["dataset_dir"])
    episodes = index["episodes"]
    frames_all = np.asarray(
        np.memmap(cache_dir / "frames.i32", dtype=np.int32, mode="r"), dtype=np.int64
    )
    vectors = np.asarray(
        np.memmap(cache_dir / "action_state.f32", dtype=np.float32, mode="r").reshape(-1, 30)
    )
    qpos_cache = np.asarray(
        np.memmap(cache_dir / "qpos_state.f32", dtype=np.float32, mode="r").reshape(-1, 14)
    )

    raw_actions, raw_qpos, raw_state, raw_cmd = [], [], [], []
    raw_lens, ret_lens, raw_starts, ret_starts = [], [], [], []
    checks: dict[str, Any] = {
        "episodes": 0,
        "cache_action_max_abs_diff": 0.0,
        "cache_state_max_abs_diff": 0.0,
        "qpos_cache_vs_npz_selected_max_abs_diff": 0.0,
        "retained_recompute_mismatch_episodes": [],
        "ep_frames_endpoint_mismatch": 0,
        "ep_frames_first_nonzero": 0,
        "ep_frames_last_not_raw_end": 0,
        "dropped_rows_total": 0,
        "dropped_rows_interior_stationary_max_abs_to_prev": 0.0,
        "dropped_rows_interior_stationary_max_abs_to_next": 0.0,
        "dropped_rows_stationary_violations": 0,
        "retained_action_gripper_vs_endpose_gripper_max_abs_diff": 0.0,
        "raw_action_gripper_vs_endpose_gripper_max_abs_diff": 0.0,
        "replay_target_vs_hdf5_action_max_abs_diff": 0.0,
        "replay_target_vs_hdf5_action_mean_abs_diff": 0.0,
    }
    row0 = {"left_pos_mm_max": 0.0, "right_pos_mm_max": 0.0,
            "left_quat_err_max": 0.0, "right_quat_err_max": 0.0,
            "left_grip_cmd_err_max": 0.0, "right_grip_cmd_err_max": 0.0,
            "initial_target_vs_hdf5_row0_max": 0.0}
    all_rows_err = {"left_sum_mm": 0.0, "right_sum_mm": 0.0, "rows": 0,
                    "left_max_mm": 0.0, "right_max_mm": 0.0,
                    "left_gt5": 0, "right_gt5": 0, "left_gt20": 0, "right_gt20": 0}
    pilot: dict[str, Any] = {"episodes": [], "offset_errors_mm": {"-1": [], "0": [], "1": []},
                             "offset_best_counts": {"-1": 0, "0": 0, "1": 0},
                             "rows_compared": 0}

    cursor = 0
    for ep_i, ep in enumerate(episodes):
        rel, task_id, retained = str(ep[0]), int(ep[1]), int(ep[2])
        task = rel.split("/")[0]
        scene = rel.split("/")[1]
        stem = Path(rel).stem
        n_expected_ret = retained
        h5_path = dataset_dir / rel
        with h5py.File(h5_path, "r") as handle:
            actions = np.asarray(handle["joint_action/vector"][:], dtype=np.float32)
            endpose = np.concatenate(
                [
                    np.asarray(handle["endpose"][k], dtype=np.float32).reshape(len(actions), -1)
                    for k in ("left_endpose", "left_gripper", "right_endpose", "right_gripper")
                ],
                axis=1,
            )
            left_cmd = np.asarray(handle["endpose/left_gripper"][:], dtype=np.float32).reshape(-1)
            right_cmd = np.asarray(handle["endpose/right_gripper"][:], dtype=np.float32).reshape(-1)
        n = len(actions)
        qpos_path = QPOS_ROOT / "raw" / task / scene / f"{stem}.npz"
        with np.load(qpos_path, allow_pickle=False) as q:
            qpos = np.concatenate(
                [
                    np.asarray(q["left_arm"], dtype=np.float32),
                    np.asarray(q["left_gripper_norm"], dtype=np.float32).reshape(-1, 1),
                    np.asarray(q["right_arm"], dtype=np.float32),
                    np.asarray(q["right_gripper_norm"], dtype=np.float32).reshape(-1, 1),
                ],
                axis=1,
            )
            endpose_env = np.asarray(q["endpose_env"], dtype=np.float32)
            q_targets = np.concatenate(
                [
                    np.asarray(q["left_arm_target"], dtype=np.float32),
                    np.asarray(q["left_gripper_cmd"], dtype=np.float32).reshape(-1, 1),
                    np.asarray(q["right_arm_target"], dtype=np.float32),
                    np.asarray(q["right_gripper_cmd"], dtype=np.float32).reshape(-1, 1),
                ],
                axis=1,
            )
            valid = np.asarray(q["valid"], dtype=bool)
            row_index = np.asarray(q["row_index"], dtype=np.int64)
            epl = np.asarray(q["endpose_left_pos_err"], dtype=np.float64) * 1000.0
            epr = np.asarray(q["endpose_right_pos_err"], dtype=np.float64) * 1000.0
        if len(qpos) != n or len(actions) != n:
            raise ValueError(f"row mismatch {rel}: {len(qpos)} {n}")
        if not valid.all() or not np.array_equal(row_index, np.arange(n)):
            raise ValueError(f"qpos validity/order problem in {rel}")

        ret_ids = frames_all[cursor : cursor + n_expected_ret]
        cursor += n_expected_ret
        rec = retained_frames(actions)
        if len(rec) != n_expected_ret or not np.array_equal(rec, ret_ids):
            checks["retained_recompute_mismatch_episodes"].append(
                {"rel": rel, "cache_n": n_expected_ret, "recomputed_n": int(len(rec)),
                 "first_diff": int(np.flatnonzero(rec != ret_ids)[0]) if len(rec) == len(ret_ids) and not np.array_equal(rec, ret_ids) else None}
            )
        if len(ret_ids) == 0 or ret_ids[0] != 0:
            checks["ep_frames_first_nonzero"] += 1
        if len(ret_ids) == 0 or ret_ids[-1] != n - 1:
            checks["ep_frames_last_not_raw_end"] += 1

        raw_set = np.zeros(n, dtype=bool)
        raw_set[ret_ids] = True
        dropped = np.flatnonzero(~raw_set)
        checks["dropped_rows_total"] += int(len(dropped))
        if len(dropped):
            dp = np.abs(actions[dropped] - actions[dropped - 1]).max(axis=1)
            dn = np.abs(actions[dropped] - actions[dropped + 1]).max(axis=1)
            checks["dropped_rows_interior_stationary_max_abs_to_prev"] = max(
                checks["dropped_rows_interior_stationary_max_abs_to_prev"], float(dp.max())
            )
            checks["dropped_rows_interior_stationary_max_abs_to_next"] = max(
                checks["dropped_rows_interior_stationary_max_abs_to_next"], float(dn.max())
            )
            checks["dropped_rows_stationary_violations"] += int(((dp >= 1e-6) | (dn >= 1e-6)).sum())

        # Cache vs source HDF5 / replay qpos.
        cache_slice = slice(cursor - n_expected_ret, cursor)
        cache_actions = vectors[cache_slice, :14]
        cache_state = vectors[cache_slice, 14:]
        cache_qpos = qpos_cache[cache_slice]
        checks["cache_action_max_abs_diff"] = max(
            checks["cache_action_max_abs_diff"], float(np.abs(cache_actions - actions[ret_ids]).max())
        )
        checks["cache_state_max_abs_diff"] = max(
            checks["cache_state_max_abs_diff"], float(np.abs(cache_state - endpose[ret_ids]).max())
        )
        checks["qpos_cache_vs_npz_selected_max_abs_diff"] = max(
            checks["qpos_cache_vs_npz_selected_max_abs_diff"],
            float(np.abs(cache_qpos - qpos[ret_ids]).max()),
        )
        # Action gripper vs endpose gripper identity.
        checks["retained_action_gripper_vs_endpose_gripper_max_abs_diff"] = max(
            checks["retained_action_gripper_vs_endpose_gripper_max_abs_diff"],
            float(np.abs(actions[ret_ids][:, GRIP] - endpose[ret_ids][:, [7, 15]]).max()),
        )
        checks["raw_action_gripper_vs_endpose_gripper_max_abs_diff"] = max(
            checks["raw_action_gripper_vs_endpose_gripper_max_abs_diff"],
            float(np.abs(actions[:, GRIP] - endpose[:, [7, 15]]).max()),
        )
        # Replay drive targets vs HDF5 commands.
        tdiff = np.abs(q_targets - actions)
        checks["replay_target_vs_hdf5_action_max_abs_diff"] = max(
            checks["replay_target_vs_hdf5_action_max_abs_diff"], float(tdiff.max())
        )
        checks["replay_target_vs_hdf5_action_mean_abs_diff"] += float(tdiff.mean()) * n

        # Row 0 measured endpose vs HDF5 row0.
        env0 = endpose_env[0].astype(np.float64)
        h0 = endpose[0].astype(np.float64)
        row0["left_pos_mm_max"] = max(row0["left_pos_mm_max"], float(np.linalg.norm(env0[0:3] - h0[0:3]) * 1000))
        row0["right_pos_mm_max"] = max(row0["right_pos_mm_max"], float(np.linalg.norm(env0[8:11] - h0[8:11]) * 1000))
        row0["left_quat_err_max"] = max(row0["left_quat_err_max"], float(1 - abs(np.dot(env0[3:7], h0[3:7]))))
        row0["right_quat_err_max"] = max(row0["right_quat_err_max"], float(1 - abs(np.dot(env0[11:15], h0[11:15]))))
        row0["left_grip_cmd_err_max"] = max(row0["left_grip_cmd_err_max"], float(abs(env0[7] - h0[7])))
        row0["right_grip_cmd_err_max"] = max(row0["right_grip_cmd_err_max"], float(abs(env0[15] - h0[15])))
        row0["initial_target_vs_hdf5_row0_max"] = max(
            row0["initial_target_vs_hdf5_row0_max"], float(np.abs(q_targets[0] - actions[0]).max())
        )
        all_rows_err["left_sum_mm"] += float(epl.sum())
        all_rows_err["right_sum_mm"] += float(epr.sum())
        all_rows_err["rows"] += int(n)
        all_rows_err["left_max_mm"] = max(all_rows_err["left_max_mm"], float(epl.max()))
        all_rows_err["right_max_mm"] = max(all_rows_err["right_max_mm"], float(epr.max()))
        all_rows_err["left_gt5"] += int((epl > 5.0).sum())
        all_rows_err["right_gt5"] += int((epr > 5.0).sum())
        all_rows_err["left_gt20"] += int((epl > 20.0).sum())
        all_rows_err["right_gt20"] += int((epr > 20.0).sum())

        # Pilot offset check, replicating QPOS_COLLECTION definition (t=1..n-1,
        # per-row max of left/right position error; best over available offsets).
        if (task, stem) in PILOTS:
            env = endpose_env.astype(np.float64)
            hh = endpose.astype(np.float64)
            ep_off_errs = {"-1": [], "0": [], "1": []}
            counts = {"-1": 0, "0": 0, "1": 0}
            for t in range(1, n):
                row_err = {}
                for off in (-1, 0, 1):
                    j = t + off
                    if j < 0 or j >= n:
                        continue
                    e = max(
                        float(np.linalg.norm(env[t, 0:3] - hh[j, 0:3]) * 1000),
                        float(np.linalg.norm(env[t, 8:11] - hh[j, 8:11]) * 1000),
                    )
                    ep_off_errs[str(off)].append(e)
                    row_err[off] = e
                    pilot["offset_errors_mm"][str(off)].append(e)
                best = min(row_err, key=row_err.get)
                counts[str(best)] += 1
                pilot["offset_best_counts"][str(best)] += 1
                pilot["rows_compared"] += 1
            pilot["episodes"].append(
                {
                    "task": task,
                    "stem": stem,
                    "rows": n,
                    "offset_pos_mean_mm": {
                        k: float(np.mean(v)) if v else None for k, v in ep_off_errs.items()
                    },
                    "offset_pos_max_mm": {
                        k: float(np.max(v)) if v else None for k, v in ep_off_errs.items()
                    },
                    "best_counts": counts,
                    "row0_row0_mm": float(max(
                        np.linalg.norm(env[0, 0:3] - hh[0, 0:3]) * 1000,
                        np.linalg.norm(env[0, 8:11] - hh[0, 8:11]) * 1000,
                    )),
                }
            )

        raw_actions.append(actions)
        raw_qpos.append(qpos)
        raw_state.append(endpose)
        raw_cmd.append(np.stack([left_cmd, right_cmd], axis=1).astype(np.float32))
        raw_lens.append(n)
        ret_lens.append(int(n_expected_ret))
        raw_starts.append(int(sum(raw_lens[:-1])) if raw_lens else 0)
        ret_starts.append(int(sum(ret_lens[:-1])) if ret_lens else 0)
        checks["episodes"] += 1

    checks["replay_target_vs_hdf5_action_mean_abs_diff"] /= max(1, sum(raw_lens))
    total_rows = max(1, all_rows_err["rows"])
    all_rows_q = {
        "rows": int(all_rows_err["rows"]),
        "left_pos_mean_mm": all_rows_err["left_sum_mm"] / total_rows,
        "right_pos_mean_mm": all_rows_err["right_sum_mm"] / total_rows,
        "left_pos_max_mm": all_rows_err["left_max_mm"],
        "right_pos_max_mm": all_rows_err["right_max_mm"],
        "left_gt5mm_rows": int(all_rows_err["left_gt5"]),
        "right_gt5mm_rows": int(all_rows_err["right_gt5"]),
        "left_gt5mm_frac": all_rows_err["left_gt5"] / total_rows,
        "right_gt5mm_frac": all_rows_err["right_gt5"] / total_rows,
        "left_gt20mm_rows": int(all_rows_err["left_gt20"]),
        "right_gt20mm_rows": int(all_rows_err["right_gt20"]),
    }
    for k in pilot["offset_errors_mm"]:
        vals = np.asarray(pilot["offset_errors_mm"][k], dtype=np.float64)
        pilot["offset_errors_mm"][k] = percentiles(vals)

    raw_actions_a = np.concatenate(raw_actions, axis=0)
    raw_qpos_a = np.concatenate(raw_qpos, axis=0)
    raw_state_a = np.concatenate(raw_state, axis=0)
    raw_cmd_a = np.concatenate(raw_cmd, axis=0)
    raw_lens_a = np.asarray(raw_lens, dtype=np.int64)
    ret_lens_a = np.asarray(ret_lens, dtype=np.int64)
    raw_starts_a = np.asarray(raw_starts, dtype=np.int64)
    ret_starts_a = np.asarray(ret_starts, dtype=np.int64)
    raw_ends_a = raw_starts_a + raw_lens_a
    ret_ends_a = ret_starts_a + ret_lens_a

    def repeat_bounds(starts, ends, lens):
        return np.repeat(starts, lens), np.repeat(ends, lens)

    raw_ep_start, raw_ep_end = repeat_bounds(raw_starts_a, raw_ends_a, raw_lens_a)
    ret_ep_start, ret_ep_end = repeat_bounds(ret_starts_a, ret_ends_a, ret_lens_a)
    raw_ep_start_at_ret = np.repeat(raw_starts_a, ret_lens_a)
    raw_ep_end_at_ret = np.repeat(raw_ends_a, ret_lens_a)
    ret_raw_len_at_ret = np.repeat(raw_lens_a, ret_lens_a)

    data = {
        "split": split,
        "cache_dir": str(cache_dir),
        "dataset_dir": str(dataset_dir),
        "episodes": episodes,
        "raw_actions": raw_actions_a,
        "raw_qpos": raw_qpos_a,
        "raw_state": raw_state_a,
        "raw_cmd": raw_cmd_a,
        "raw_ep_start": raw_ep_start,
        "raw_ep_end": raw_ep_end,
        "raw_lens": raw_lens_a,
        "ret_lens": ret_lens_a,
        "frames": frames_all,
        "ret_actions": np.ascontiguousarray(vectors[:, :14]),
        "ret_state": np.ascontiguousarray(vectors[:, 14:]),
        "ret_qpos": np.ascontiguousarray(qpos_cache),
        "ret_cmd": np.ascontiguousarray(vectors[:, 14:][:, [7, 15]]),
        "ret_ep_start": ret_ep_start,
        "ret_ep_end": ret_ep_end,
        "raw_ep_start_at_ret": raw_ep_start_at_ret,
        "raw_ep_end_at_ret": raw_ep_end_at_ret,
        "ret_raw_len_at_ret": ret_raw_len_at_ret,
        "task_names": index["meta"]["task_names"],
        "checks": checks,
        "row0": row0,
        "all_rows_alignment": all_rows_q,
        "pilot": pilot,
    }
    return data


def structure_metrics(data: dict[str, Any], amin: np.ndarray, amax: np.ndarray) -> dict[str, Any]:
    split = data["split"]
    raw_lens = data["raw_lens"]
    ret_lens = data["ret_lens"]
    raw_total = int(raw_lens.sum())
    ret_total = int(ret_lens.sum())
    raw_starts = np.concatenate([[0], np.cumsum(raw_lens)[:-1]])
    raw_ends = np.cumsum(raw_lens)
    ret_starts = np.concatenate([[0], np.cumsum(ret_lens)[:-1]])
    ret_ends = np.cumsum(ret_lens)
    frames = data["frames"]
    ret_t = np.arange(ret_total)
    raw_ep_start_at_ret_global = np.repeat(raw_starts, ret_lens)
    obs_raw = raw_ep_start_at_ret_global + frames  # global raw row of retained obs
    raw_actions = data["raw_actions"]
    ret_actions = data["ret_actions"]
    ep_start_t = np.repeat(ret_starts, ret_lens)
    ep_end_t = np.repeat(ret_ends, ret_lens)
    raw_ep_start_at_ret = np.repeat(raw_starts, ret_lens)
    raw_ep_end_at_ret = np.repeat(raw_ends, ret_lens)

    # Gap distribution between consecutive retained raw rows.
    gaps = []
    for s, e in zip(ret_starts, ret_ends):
        ids = frames[s:e]
        if len(ids) > 1:
            gaps.append(np.diff(ids))
    gaps = np.concatenate(gaps) if gaps else np.zeros(0, dtype=np.int64)
    gap_counts = {str(int(k)): int(v) for k, v in zip(*np.unique(gaps, return_counts=True))}
    gap_stats = percentiles(gaps)
    gap_stats.update(
        {
            "distribution": gap_counts,
            "frac_gap_1": float((gaps == 1).mean()),
            "frac_gap_gt_1": float((gaps > 1).mean()),
            "frac_gap_gt_2": float((gaps > 2).mean()),
            "frac_gap_gt_4": float((gaps > 4).mean()),
            "total_skipped_raw_rows": int((gaps - 1).sum()),
        }
    )

    def ep_gap(values):
        return percentiles(values)

    # Current retained t+32 future observation: raw offset f_{t+32}-f_t.
    fut_gap = []
    action_win_gap = []  # full 32 retained action window t..t+31
    next_start_gap = []  # a_{t+32} first next action raw offset
    next_full_span = []  # a_{t+32}..a_{t+63} raw span (full windows)
    cond_shift_gap = []  # a_t..a_{t+31} raw span
    for s, e, rs, re in zip(ret_starts, ret_ends, raw_starts, raw_ends):
        ids = frames[s:e]
        L = len(ids)
        nraw = int(re - rs)
        for t in range(L):
            if t + CHUNK < L:
                d = int(ids[t + CHUNK] - ids[t])
                fut_gap.append(d)
                next_start_gap.append(d)
            if t + CHUNK - 1 < L:
                action_win_gap.append(int(ids[t + CHUNK - 1] - ids[t]))
                cond_shift_gap.append(int(ids[t + CHUNK - 1] - ids[t]))
            if t + CHUNK < L:
                # full next 32-step target needs t+63 < L and raw row exists
                if t + 2 * CHUNK - 1 < L:
                    next_full_span.append(int(ids[t + 2 * CHUNK - 1] - ids[t]))
    fut_gap = np.asarray(fut_gap, dtype=np.int64)
    action_win_gap_arr = np.asarray(action_win_gap, dtype=np.int64)
    next_full_span_arr = np.asarray(next_full_span, dtype=np.int64)

    # Distribution of future gap conditional on valid t+32; also by task.
    per_task = {}
    task_id = {name: i for i, name in enumerate(data["task_names"])}
    for task_name, tid in task_id.items():
        vals_raw, vals_ret, tg = [], [], []
        for ep_i, ep in enumerate(data["episodes"]):
            if int(ep[1]) != tid:
                continue
            vals_raw.append(int(raw_lens[ep_i]))
            vals_ret.append(int(ret_lens[ep_i]))
            s, e = ret_starts[ep_i], ret_ends[ep_i]
            ids = frames[s:e]
            for t in range(len(ids) - CHUNK):
                tg.append(int(ids[t + CHUNK] - ids[t]))
        per_task[task_name] = {
            "episodes": len(vals_raw),
            "raw_rows": int(sum(vals_raw)),
            "retained_frames": int(sum(vals_ret)),
            "retained_fraction": float(sum(vals_ret) / max(1, sum(vals_raw))),
            "future_t+32_raw_gap_mean": float(np.mean(tg)) if tg else None,
            "future_t+32_raw_gap_p50": float(np.percentile(tg, 50)) if tg else None,
            "future_t+32_raw_gap_p90": float(np.percentile(tg, 90)) if tg else None,
            "future_t+32_raw_gap_max": int(max(tg)) if tg else None,
        }

    # Label drift: retained target vs raw target at the same label index k.
    def label_drift(k: int, offset: int) -> dict[str, Any]:
        # retained obs r_t; retained target r_{t+offset+k}; raw target f_t+offset+k.
        valid = (ret_t + offset + k < ep_end_t) & (obs_raw + offset + k < raw_ep_end_at_ret)
        if not valid.any():
            return {"k": k, "n": 0}
        a_ret = ret_actions[(ret_t + offset + k)[valid]]
        a_raw = raw_actions[(obs_raw + offset + k)[valid]]
        diff = np.abs(a_ret.astype(np.float64) - a_raw.astype(np.float64))
        an = normalize(a_ret.astype(np.float64), amin, amax)
        bn = normalize(a_raw.astype(np.float64), amin, amax)
        return {
            "k": k,
            "n": int(valid.sum()),
            "eq_frac_1e-6": float((diff.max(axis=1) <= 1e-6).mean()),
            "arm_mae_raw": float(diff[:, ARM].mean()),
            "grip_mae_raw": float(diff[:, GRIP].mean()),
            "weighted_l1_norm": float(weighted_l1(an, bn).mean()),
        }

    drift_causal = [label_drift(k, 1) for k in range(CHUNK)]
    drift_legacy = [label_drift(k, 0) for k in range(CHUNK)]
    # JEPA current conditioning window (retained a_t..a_{t+31}) vs raw needed
    # a_{f_t+1}..a_{f_t+32}: compare at the same label position k.
    jepa_cond_mismatch = []
    for k in range(CHUNK):
        valid = (ret_t + k < ep_end_t) & (obs_raw + 1 + k < raw_ep_end_at_ret)
        if not valid.any():
            jepa_cond_mismatch.append({"k": k, "n": 0})
            continue
        a_cond = ret_actions[(ret_t + k)[valid]]
        a_need = raw_actions[(obs_raw + 1 + k)[valid]]
        diff = np.abs(a_cond.astype(np.float64) - a_need.astype(np.float64))
        jepa_cond_mismatch.append(
            {
                "k": k,
                "n": int(valid.sum()),
                "eq_frac_1e-6": float((diff.max(axis=1) <= 1e-6).mean()),
                "arm_mae_raw": float(diff[:, ARM].mean()),
                "weighted_l1_norm": float(
                    weighted_l1(
                        normalize(a_cond.astype(np.float64), amin, amax),
                        normalize(a_need.astype(np.float64), amin, amax),
                    ).mean()
                ),
            }
        )

    # Retained current conditioning vs retained needed next chunk (pure shift).
    jepa_shift = []
    for k in range(CHUNK):
        valid = (ret_t + k < ep_end_t) & (ret_t + 1 + k < ep_end_t)
        if not valid.any():
            jepa_shift.append({"k": k, "n": 0})
            continue
        a_old = ret_actions[(ret_t + k)[valid]]
        a_new = ret_actions[(ret_t + 1 + k)[valid]]
        diff = np.abs(a_old.astype(np.float64) - a_new.astype(np.float64))
        jepa_shift.append(
            {
                "k": k,
                "n": int(valid.sum()),
                "eq_frac_1e-6": float((diff.max(axis=1) <= 1e-6).mean()),
                "arm_mae_raw": float(diff[:, ARM].mean()),
                "weighted_l1_norm": float(
                    weighted_l1(
                        normalize(a_old.astype(np.float64), amin, amax),
                        normalize(a_new.astype(np.float64), amin, amax),
                    ).mean()
                ),
            }
        )

    return {
        "episodes": int(len(data["episodes"])),
        "raw_rows": raw_total,
        "retained_frames": ret_total,
        "dropped_raw_rows": int(raw_total - ret_total),
        "retained_fraction": float(ret_total / raw_total),
        "dropped_fraction": float(1.0 - ret_total / raw_total),
        "retained_gap": gap_stats,
        "per_task": per_task,
        "future_obs_t_plus_32": {
            **ep_gap(fut_gap),
            "frac_eq_32": float((fut_gap == 32).mean()),
            "frac_gt_32": float((fut_gap > 32).mean()),
            "frac_ge_36": float((fut_gap >= 36).mean()),
        },
        "current_action_window_32_raw_span": {
            **ep_gap(action_win_gap_arr),
            "span_definition": "f_{t+31} - f_t (raw index difference; 31 when no frames dropped)",
            "frac_eq_31": float((action_win_gap_arr == 31).mean()),
            "frac_eq_32": float((action_win_gap_arr == 32).mean()),
        },
        "current_next_action_window_32_full_raw_span": {
            **ep_gap(next_full_span_arr),
            "n_definition": "t+63 < retained_len; span f_{t+63}-f_t",
        },
        "label_drift_causal_retained_vs_raw": drift_causal,
        "label_drift_legacy_retained_vs_raw": drift_legacy,
        "jepa_current_conditioning_vs_raw_needed": jepa_cond_mismatch,
        "jepa_current_conditioning_vs_retained_needed": jepa_shift,
    }


def build_spaces(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    frames = data["frames"]
    nret = len(frames)
    nraw = len(data["raw_actions"])
    spaces: dict[str, dict[str, Any]] = {}
    spaces["retained"] = {
        "name": "retained",
        "actions": data["ret_actions"],
        "t_idx": np.arange(nret, dtype=np.int64),
        "ep_start": data["ret_ep_start"],
        "ep_end": data["ret_ep_end"],
        "qpos": data["ret_qpos"],
        "cmd": data["ret_cmd"],
        "obs_raw_ids": frames,
    }
    spaces["raw"] = {
        "name": "raw",
        "actions": data["raw_actions"],
        "t_idx": np.arange(nraw, dtype=np.int64),
        "ep_start": data["raw_ep_start"],
        "ep_end": data["raw_ep_end"],
        "qpos": data["raw_qpos"],
        "cmd": data["raw_cmd"],
        "obs_raw_ids": np.arange(nraw, dtype=np.int64),
    }
    spaces["retained_raw_targets"] = {
        "name": "retained_raw_targets",
        "actions": data["raw_actions"],
        "t_idx": data["raw_ep_start_at_ret"] + frames.astype(np.int64),
        "ep_start": data["raw_ep_start_at_ret"],
        "ep_end": data["raw_ep_end_at_ret"],
        "qpos": data["raw_qpos"][data["raw_ep_start_at_ret"] + frames],
        "cmd": data["raw_cmd"][data["raw_ep_start_at_ret"] + frames],
        "obs_raw_ids": data["raw_ep_start_at_ret"] + frames,
    }
    return spaces


def window_metrics(
    space: dict[str, Any],
    pred: np.ndarray,
    pred_valid: np.ndarray | None,
    offset: int,
    horizon: int,
    amin: np.ndarray,
    amax: np.ndarray,
) -> dict[str, Any]:
    t_idx = space["t_idx"]
    ep_s = space["ep_start"]
    ep_e = space["ep_end"]
    actions = space["actions"]
    n = len(t_idx)
    steps = np.arange(horizon, dtype=np.int64)
    idx = t_idx[:, None] + offset + steps[None, :]
    mask = (idx >= ep_s[:, None]) & (idx < ep_e[:, None])
    pv = np.ones(n, dtype=bool) if pred_valid is None else np.asarray(pred_valid, dtype=bool)
    idxc = np.clip(idx, ep_s[:, None], (ep_e - 1)[:, None])
    target = actions[idxc].astype(np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    pred_n = normalize(pred_arr, amin, amax)
    targ_n = normalize(target, amin, amax)
    err = np.abs(pred_arr[:, None, :] - target)
    wl1 = (np.abs(pred_n[:, None, :] - targ_n) * WEIGHTS).sum(-1) / WSUM

    out: dict[str, Any] = {
        "prediction": "constant per frame (broadcast over horizon)",
        "offset": int(offset),
        "horizon": int(horizon),
        "windows_with_predictor": int(pv.sum()),
    }
    first_valid = mask[:, 0] & pv
    out["first_step_n"] = int(first_valid.sum())
    if first_valid.any():
        fe = err[first_valid, 0]
        fg = np.abs(pred_arr[first_valid][:, GRIP] - target[first_valid, 0][:, GRIP])
        out.update(
            {
                "first_step_l1": float(wl1[first_valid, 0].mean()),
                "first_step_arm_mae": float(fe[:, ARM].mean()),
                "first_step_grip_mae": float(fe[:, GRIP].mean()),
                "first_step_grip_exact_frac": float((fg <= 1e-7).mean()),
                "first_step_grip_tol1e-6_frac": float((fg <= 1e-6).mean()),
            }
        )
    else:
        out.update({"first_step_l1": None})

    # Lead action_timing_audit.py "strict" subset: t + EXEC < episode_end
    # (one frame stricter than full 16-step validity for offset 0).
    lead_strict = (t_idx + EXEC < ep_e) & pv
    out["lead_strict16_n"] = int(lead_strict.sum())
    if lead_strict.any():
        fe = err[lead_strict, 0]
        fg = np.abs(pred_arr[lead_strict][:, GRIP] - target[lead_strict, 0][:, GRIP])
        out["first_step_l1_lead_strict16"] = float(wl1[lead_strict, 0].mean())
        out["first_step_arm_mae_lead_strict16"] = float(fe[:, ARM].mean())
        out["first_step_grip_exact_frac_lead_strict16"] = float((fg <= 1e-7).mean())

    strict = mask.all(axis=1) & pv
    out["strict_n"] = int(strict.sum())
    if strict.any():
        se = err[strict]
        sg = np.abs(pred_arr[strict][:, None, GRIP] - target[strict][:, :, GRIP])
        out.update(
            {
                "strict_l1": float(wl1[strict].mean()),
                "strict_arm_mae": float(se[:, :, ARM].mean()),
                "strict_grip_mae": float(se[:, :, GRIP].mean()),
                "strict_grip_exact_frac": float((sg <= 1e-7).mean()),
                "strict_grip_tol1e-6_frac": float((sg <= 1e-6).mean()),
            }
        )

    any_valid = mask.any(axis=1) & pv
    out["masked_valid_frames"] = int(any_valid.sum())
    out["masked_valid_steps"] = int((mask & pv[:, None]).sum())
    if any_valid.any():
        per_frame = (wl1 * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
        m = mask & pv[:, None]
        me = err[m]
        out.update(
            {
                "masked_frame_l1": float(per_frame[any_valid].mean()),
                "masked_micro_l1": float(wl1[m].mean()),
                "masked_raw_mae": float(me.mean()),
                "masked_arm_mae": float(me[:, ARM].mean()),
                "masked_grip_mae": float(me[:, GRIP].mean()),
            }
        )
    return out


def baselines(data: dict[str, Any], amin: np.ndarray, amax: np.ndarray) -> dict[str, Any]:
    spaces = build_spaces(data)
    result: dict[str, Any] = {}
    for space_name, space in spaces.items():
        actions = space["actions"]
        t_idx = space["t_idx"]
        ep_s = space["ep_start"]
        ep_e = space["ep_end"]
        q = space["qpos"]
        cmd = space["cmd"]
        copy_meas = q.copy()
        copy_cmd = q.copy()
        copy_cmd[:, GRIP] = cmd
        curr = actions[t_idx]
        prev_valid = (t_idx - 1 >= ep_s) & (t_idx - 1 < ep_e)
        prev = np.zeros_like(curr)
        prev[prev_valid] = actions[t_idx[prev_valid] - 1]
        next_valid = (t_idx + 1 < ep_e)
        nxt = np.zeros_like(curr)
        nxt[next_valid] = actions[t_idx[next_valid] + 1]
        base_preds = {
            "copy_measured_state": (copy_meas, None),
            "copy_cmd_gripper": (copy_cmd, None),
            "persistence_current_a_t": (curr, None),
            "persistence_prev_a_t-1": (prev, prev_valid),
            "persistence_next_a_t+1": (nxt, next_valid),
        }
        space_result: dict[str, Any] = {}
        for offset, horizon in ((0, EXEC), (0, CHUNK), (1, EXEC), (1, CHUNK), (32, EXEC), (32, CHUNK)):
            win_name = f"offset{offset}_H{horizon}"
            win_preds = dict(base_preds)
            if offset == 32:
                # P0 next-action reference baselines.
                tp_valid = (t_idx + offset - 1 >= ep_s) & (t_idx + offset - 1 < ep_e)
                tp = np.zeros_like(curr)
                tp[tp_valid] = actions[t_idx[tp_valid] + offset - 1]
                ts_valid = (t_idx + offset < ep_e)
                ts = np.zeros_like(curr)
                ts[ts_valid] = actions[t_idx[ts_valid] + offset]
                win_preds["persistence_a_t+offset-1"] = (tp, tp_valid)
                win_preds["target_start_oracle_a_t+offset"] = (ts, ts_valid)
            win_out = {}
            for name, (pred, pv) in win_preds.items():
                win_out[name] = window_metrics(space, pred, pv, offset, horizon, amin, amax)
            space_result[win_name] = win_out
        result[space_name] = space_result
    return result


def a1_alignment(data: dict[str, Any], amin: np.ndarray, amax: np.ndarray) -> dict[str, Any]:
    ret_actions = data["ret_actions"]
    frames = data["frames"]
    ret_lens = data["ret_lens"]
    ret_starts = np.concatenate([[0], np.cumsum(ret_lens)[:-1]])
    ret_ends = np.cumsum(ret_lens)
    raw_actions = data["raw_actions"]
    raw_lens = data["raw_lens"]
    raw_starts = np.concatenate([[0], np.cumsum(raw_lens)[:-1]])
    raw_ends = np.cumsum(raw_lens)

    def diff_stats(a_old, a_new):
        diff = np.abs(a_old.astype(np.float64) - a_new.astype(np.float64))
        per_frame_arm_mean = diff[:, ARM].mean(axis=1)
        per_frame_max = diff.max(axis=1)
        return {
            "n": int(len(diff)),
            "mean_abs_arm_rad": float(diff[:, ARM].mean()),
            "mean_abs_grip_norm": float(diff[:, GRIP].mean()),
            "p50_per_frame_arm_mean": float(np.percentile(per_frame_arm_mean, 50)),
            "p90_per_frame_arm_mean": float(np.percentile(per_frame_arm_mean, 90)),
            "p99_per_frame_arm_mean": float(np.percentile(per_frame_arm_mean, 99)),
            "max_abs_any_dim": float(diff.max()),
            "frac_frame_arm_mean_gt_0.01rad": float((per_frame_arm_mean > 0.01).mean()),
            "frac_frame_arm_mean_gt_0.05rad": float((per_frame_arm_mean > 0.05).mean()),
            "frac_frame_max_gt_0.1rad": float((per_frame_max > 0.1).mean()),
            "exact_equal_frac": float((diff.max(axis=1) <= 1e-7).mean()),
            "weighted_l1_norm_between": float(
                weighted_l1(
                    normalize(a_old.astype(np.float64), amin, amax),
                    normalize(a_new.astype(np.float64), amin, amax),
                ).mean()
            ),
        }

    # A1 current history at retained frame t: a_{t-1}; last executed at state t: a_t.
    idx_prev = np.concatenate([np.arange(s + 1, e) for s, e in zip(ret_starts, ret_ends)])
    a1_prev_vs_last = diff_stats(ret_actions[idx_prev - 1], ret_actions[idx_prev])
    # Next-history current code: a_{t+31} at future obs t+32; actual last executed: a_{t+32}.
    idx_next = np.concatenate(
        [np.arange(s, e - CHUNK) for s, e in zip(ret_starts, ret_ends)]
    )
    a1_next_prev_vs_last = diff_stats(
        ret_actions[idx_next + CHUNK - 1], ret_actions[idx_next + CHUNK]
    )
    # Raw-space naive previous action a_{t-1} vs a_t (for reference).
    ridx = np.concatenate([np.arange(s + 1, e) for s, e in zip(raw_starts, raw_ends)])
    raw_prev_vs_curr = diff_stats(raw_actions[ridx - 1], raw_actions[ridx])
    # First retained frames: current A1 mask=False; corrected protocol would use a_t.
    first_idx = ret_starts
    first_actions = ret_actions[first_idx].astype(np.float64)
    # Raw first rows for reference.
    raw_first = raw_actions[raw_starts].astype(np.float64)
    return {
        "retained_current_a1_prev_vs_actual_last": a1_prev_vs_last,
        "retained_next_a1_prev_vs_actual_last": a1_next_prev_vs_last,
        "raw_prev_a_t-1_vs_a_t": raw_prev_vs_curr,
        "retained_first_frames": {
            "n": int(len(first_idx)),
            "frac_of_retained_frames": float(len(first_idx) / len(ret_actions)),
            "mean_abs_arm_rad": float(np.abs(first_actions[:, ARM]).mean()),
            "max_abs_arm_rad": float(np.abs(first_actions[:, ARM]).max()),
            "frac_arm_dims_nonzero_gt_1e-6": float((np.abs(first_actions[:, ARM]) > 1e-6).mean()),
        },
        "raw_first_frames": {
            "n": int(len(raw_first)),
            "mean_abs_arm_rad": float(np.abs(raw_first[:, ARM]).mean()),
            "max_abs_arm_rad": float(np.abs(raw_first[:, ARM]).max()),
        },
    }


def main() -> None:
    stats = json.loads((DATA / "robotwin_v2_cache_train" / "robotwin_stats.json").read_text())
    amin = np.asarray(stats["robotwin2"]["action"]["min"], dtype=np.float64)
    amax = np.asarray(stats["robotwin2"]["action"]["max"], dtype=np.float64)
    payload: dict[str, Any] = {
        "scope": (
            "Independent read-only timing audit of Roll-JEPA V2 RoboTwin data. All numbers are "
            "offline baselines/diagnostics; no model training, no closed-loop claim."
        ),
        "repo_commit": "19b11edcc3fe0647244c57fb3c4286d4b6577c41",
        "branch": "experiment/rolljepa-v2",
        "chunk": CHUNK,
        "exec_horizon": EXEC,
        "normalization": {
            "source": "data/robotwin_v2_cache_train/robotwin_stats.json robotwin2.action",
            "formula": "2*(x-min)/(max-min)-1; weights arm=1, gripper=0.2; divide by 12.4",
            "action_min": amin.tolist(),
            "action_max": amax.tolist(),
        },
        "definitions": {
            "space_retained": "observation at retained frame r_t; targets in retained index space; matches current cache protocol.",
            "space_raw": "observation at every raw HDF5 row t; targets in raw index space; exact +1/+32 physics steps.",
            "space_retained_raw_targets": "observation at retained frame r_t (raw f_t); targets in raw rows f_t+offset+k; isolates window-definition effect holding observations fixed.",
            "masked_frame_l1": "frame-weighted mean of per-frame mean weighted L1 over valid steps (matches metrics.py / existing report Exec16 and full-chunk L1).",
            "masked_micro_l1": "micro mean over valid frame-step entries (lead exec16_l1_masked; differs from report Exec16).",
            "strict_l1": "mean weighted L1 over frames where all H target steps are valid (correct all-H-valid definition; for H=16, offset=0 this is t+15<end).",
            "lead_strict16": "lead action_timing_audit.py subset t+16<end; one frame stricter than full 16-step validity at offset 0; only used for cross-checking lead first-step numbers.",
            "offset0_legacy": "target a_t..a_{t+H-1} (current dataset).",
            "offset1_causal": "target a_{t+1}..a_{t+H} (candidate causal protocol).",
            "offset32_old_next": "target a_{t+32}..a_{t+63} (current next-action branch start; old next-persistence comparison).",
        },
        "splits": {},
    }
    for split in SPLITS:
        print(f"[audit] loading {split}", flush=True)
        data = load_split(split)
        print("[audit] structure", split, flush=True)
        structure = structure_metrics(data, amin, amax)
        print("[audit] baselines", split, flush=True)
        base = baselines(data, amin, amax)
        print("[audit] A1 alignment", split, flush=True)
        a1 = a1_alignment(data, amin, amax)
        payload["splits"][split] = {
            "checks": data["checks"],
            "row0_validation": data["row0"],
            "all_rows_alignment": data["all_rows_alignment"],
            "pilot_alignment": data["pilot"],
            "structure": structure,
            "baselines": base,
            "a1_history_alignment": a1,
        }
    OUT.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
