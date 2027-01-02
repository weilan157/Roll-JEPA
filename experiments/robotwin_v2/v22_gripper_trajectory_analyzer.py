"""V2.2 P0.2 gripper trajectory diagnostics from saved V2.2 rollout trajectories.

Reads trajectories saved by v22_rollout_diagnostics.py and computes:
- event F1 at +/-1/2/4/8 step tolerances (overall / left / right / per task);
- first-event and first-close timing errors, early/late matches;
- false alarms per episode, episodes with false alarms, predicted vs target
  event counts, open/close direction counts;
- false-alarm concentration at 16-step block boundaries vs a uniform baseline;
- consecutive-event intervals / rapid chatter;
- left/right side confusion;
- post-close hold and reopening within four steps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

GRIPPER = (6, 13)
TOLERANCES = (1, 2, 4, 8)
SIDE_NAMES = ("left", "right")


def _events(open_flags: np.ndarray) -> list[tuple[int, int]]:
    events = []
    for i in range(1, len(open_flags)):
        if bool(open_flags[i]) != bool(open_flags[i - 1]):
            # 0 = close (open -> closed), 1 = open (closed -> open)
            events.append((i, 1 if bool(open_flags[i]) else 0))
    return events


def _match(
    target: list[tuple[int, int]], pred: list[tuple[int, int]], tolerance: int
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    used: set[int] = set()
    matches: list[tuple[int, int, int]] = []
    unmatched_t: list[tuple[int, int]] = []
    for ts, tt in target:
        candidates = [
            (idx, ps)
            for idx, (ps, pt) in enumerate(pred)
            if idx not in used and pt == tt and abs(ps - ts) <= tolerance
        ]
        if candidates:
            idx, ps = min(candidates, key=lambda item: abs(item[1] - ts))
            used.add(idx)
            matches.append((ts, ps, tt))
        else:
            unmatched_t.append((ts, tt))
    unmatched_p = [event for idx, event in enumerate(pred) if idx not in used]
    return matches, unmatched_t, unmatched_p


def _f1(tp: int, fp: int, fn: int) -> dict[str, Any]:
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": tp / (tp + fp) if tp + fp > 0 else None,
        "recall": tp / (tp + fn) if tp + fn > 0 else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None,
    }


def analyze_run(
    npz_path: Path,
    rollout_json: dict[str, Any],
    *,
    variant: str,
    split: str,
    mode: str,
    horizon: int,
    episode_ids: list[int],
) -> dict[str, Any]:
    prefix = f"{mode}_H{horizon}"
    arrays = np.load(npz_path)
    meta = rollout_json["variants"][variant]["splits"][split]["runs"][f"{mode}_H{horizon}"]["episode_meta"]
    tasks = sorted({meta[str(ep)]["task"] for ep in episode_ids if str(ep) in meta})
    per_task: dict[str, dict[str, Any]] = {}
    episodes_out: dict[str, Any] = {}
    # global pooled accumulators
    pooled = {
        "target_events": {name: {"open": 0, "close": 0} for name in SIDE_NAMES},
        "pred_events": {name: {"open": 0, "close": 0} for name in SIDE_NAMES},
        "matches": {name: 0 for name in SIDE_NAMES},
        "fp_offsets": [],
        "target_offsets": [],
        "side_confusion": 0,
        "pred_intervals": [],
        "target_intervals": [],
        "first_event_err": [],
        "first_close_err": [],
        "first_open_err": [],
        "early": 0,
        "exact": 0,
        "late": 0,
        "matches_tol8": 0,
        "early_gt4": 0,
        "late_gt4": 0,
        "post_close_hold_pred": [],
        "post_close_hold_target": [],
        "post_close_reopen": 0,
        "post_close_matches": 0,
        "episodes_with_fp": 0,
        "episodes_with_tp": 0,
        "episodes": 0,
        "fp_episode_counts": [],
        "matches_tol": {tol: [0, 0, 0] for tol in TOLERANCES},
    }
    for ep in episode_ids:
        key = str(ep)
        if key not in meta:
            continue
        pred = np.asarray(arrays[f"{prefix}_{ep}_pred"])
        target = np.asarray(arrays[f"{prefix}_{ep}_target"])
        prev = np.asarray(arrays[f"{prefix}_{ep}_prev"])
        prepend = 1 if prev.size == 14 else 0
        if prepend:
            pred_full = np.concatenate([prev[None], pred], axis=0)
            target_full = np.concatenate([prev[None], target], axis=0)
        else:
            pred_full, target_full = pred, target
        task = meta[key]["task"]
        task_acc = per_task.setdefault(
            task,
            {
                "episodes": 0,
                "episodes_with_fp": 0,
                "episodes_with_tp": 0,
                "fp_episode_counts": [],
                "matches_tol": {tol: [0, 0, 0] for tol in TOLERANCES},
                "target_events": 0,
                "pred_events": 0,
                "first_event_err": [],
                "first_close_err": [],
                "side_confusion": 0,
                "early": 0,
                "exact": 0,
                "late": 0,
                "matches_tol8": 0,
                "early_gt4": 0,
                "late_gt4": 0,
                "fp_offsets": [],
                "target_offsets": [],
                "pred_intervals": [],
                "target_intervals": [],
                "post_close_hold_pred": [],
                "post_close_hold_target": [],
                "post_close_reopen": 0,
                "post_close_matches": 0,
                "matches1": [0, 0, 0],
            },
        )
        task_acc["episodes"] += 1
        pooled["episodes"] += 1
        ep_events: dict[str, Any] = {}
        ep_fp_any = False
        ep_tp_any = False
        for g, name in enumerate(SIDE_NAMES):
            target_events_full = _events(target_full[:, GRIPPER[g]] >= 0.5)
            pred_events_full = _events(pred_full[:, GRIPPER[g]] >= 0.5)
            target_events = [(step - prepend, typ) for step, typ in target_events_full]
            pred_events = [(step - prepend, typ) for step, typ in pred_events_full]
            for typ, label in ((1, "open"), (0, "close")):
                pooled["target_events"][name][label] += sum(1 for _, t in target_events if t == typ)
                pooled["pred_events"][name][label] += sum(1 for _, t in pred_events if t == typ)
            task_acc["target_events"] += len(target_events)
            task_acc["pred_events"] += len(pred_events)
            tol_counts = {}
            for tol in TOLERANCES:
                matches, unmatched_t, unmatched_p = _match(target_events, pred_events, tol)
                tp, fp, fn = len(matches), len(unmatched_p), len(unmatched_t)
                pooled["matches_tol"][tol][0] += tp
                pooled["matches_tol"][tol][1] += fp
                pooled["matches_tol"][tol][2] += fn
                task_acc["matches_tol"][tol][0] += tp
                task_acc["matches_tol"][tol][1] += fp
                task_acc["matches_tol"][tol][2] += fn
                tol_counts[str(tol)] = _f1(tp, fp, fn)
                if tol == 1:
                    task_acc["matches1"][0] += tp
                    task_acc["matches1"][1] += fp
                    task_acc["matches1"][2] += fn
                if tol == 8:
                    for ts, ps, typ in matches:
                        diff = ps - ts
                        pooled["matches_tol8"] += 1
                        task_acc["matches_tol8"] += 1
                        if diff < -1:
                            pooled["early"] += 1
                            task_acc["early"] += 1
                            if diff < -4:
                                pooled["early_gt4"] += 1
                                task_acc["early_gt4"] += 1
                        elif diff > 1:
                            pooled["late"] += 1
                            task_acc["late"] += 1
                            if diff > 4:
                                pooled["late_gt4"] += 1
                                task_acc["late_gt4"] += 1
                        else:
                            pooled["exact"] += 1
                            task_acc["exact"] += 1
                if tol == 1:
                    # side confusion: unmatched target event matched by opposite-side same-direction pred within tolerance
                    for ts, tt in unmatched_t:
                        other_events = _events(
                            (pred_full if g == 0 else pred_full)[:, GRIPPER[1 - g]] >= 0.5
                        )
                        other = [(step - prepend, typ) for step, typ in other_events]
                        if any(typ == tt and abs(step - ts) <= tol for step, typ in other):
                            pooled["side_confusion"] += 1
                            task_acc["side_confusion"] += 1
                if tol == 1:
                    # boundary concentration of false positives at the primary tolerance
                    for step, _ in unmatched_p:
                        if step >= 0:
                            pooled["fp_offsets"].append(int(step % horizon))
                            task_acc["fp_offsets"].append(int(step % horizon))
                    for step, _ in pred_events:
                        if step >= 0:
                            pooled["target_offsets"].append(int(step % horizon))
                            task_acc["target_offsets"].append(int(step % horizon))
                if tol == 1:
                    ep_fp_any = ep_fp_any or fp > 0
                    ep_tp_any = ep_tp_any or tp > 0
            # timing errors
            if target_events and pred_events:
                first_t = min(step for step, _ in target_events)
                first_p = min(step for step, _ in pred_events)
                pooled["first_event_err"].append(first_p - first_t)
                task_acc["first_event_err"].append(first_p - first_t)
            for typ, key_name in ((0, "first_close_err"), (1, "first_open_err")):
                t_steps = [step for step, t in target_events if t == typ]
                p_steps = [step for step, t in pred_events if t == typ]
                if t_steps and p_steps:
                    pooled[key_name].append(min(p_steps) - min(t_steps))
                    if key_name == "first_close_err":
                        task_acc["first_close_err"].append(min(p_steps) - min(t_steps))
            # intervals (same gripper, all predicted/target events)
            for events, interval_key in ((pred_events, "pred_intervals"), (target_events, "target_intervals")):
                steps = sorted(step for step, _ in events)
                intervals = [b - a for a, b in zip(steps[:-1], steps[1:])]
                pooled[interval_key].extend(intervals)
                task_acc[interval_key].extend(intervals)
            # post-close hold within 4 executed steps after a tol-4 matched close
            matches, _, _ = _match(target_events, pred_events, 4)
            for ts, ps, typ in matches:
                if typ != 0:
                    continue
                pooled["post_close_matches"] += 1
                task_acc["post_close_matches"] += 1
                p_idx = ps + prepend
                t_idx = ts + prepend
                for j in range(1, 5):
                    if p_idx + j < len(pred_full):
                        pooled["post_close_hold_pred"].append(0.0 if bool(pred_full[p_idx + j, GRIPPER[g]] >= 0.5) else 1.0)
                        task_acc["post_close_hold_pred"].append(
                            0.0 if bool(pred_full[p_idx + j, GRIPPER[g]] >= 0.5) else 1.0
                        )
                    if t_idx + j < len(target_full):
                        pooled["post_close_hold_target"].append(
                            0.0 if bool(target_full[t_idx + j, GRIPPER[g]] >= 0.5) else 1.0
                        )
                        task_acc["post_close_hold_target"].append(
                            0.0 if bool(target_full[t_idx + j, GRIPPER[g]] >= 0.5) else 1.0
                        )
                if any(
                    p_idx + j < len(pred_full)
                    and bool(pred_full[p_idx + j, GRIPPER[g]] >= 0.5)
                    for j in range(1, 5)
                ):
                    pooled["post_close_reopen"] += 1
                    task_acc["post_close_reopen"] += 1
            ep_events[name] = {
                "target_events": len(target_events),
                "pred_events": len(pred_events),
                "target_open": sum(1 for _, t in target_events if t == 1),
                "target_close": sum(1 for _, t in target_events if t == 0),
                "pred_open": sum(1 for _, t in pred_events if t == 1),
                "pred_close": sum(1 for _, t in pred_events if t == 0),
                "f1_by_tolerance": tol_counts,
            }
        if ep_fp_any:
            pooled["episodes_with_fp"] += 1
            task_acc["episodes_with_fp"] += 1
        if ep_tp_any:
            pooled["episodes_with_tp"] += 1
            task_acc["episodes_with_tp"] += 1
        # FP count at tol1 across both grippers
        fp_ep = 0
        for g in range(2):
            te = [(s - prepend, t) for s, t in _events(target_full[:, GRIPPER[g]] >= 0.5)]
            pe = [(s - prepend, t) for s, t in _events(pred_full[:, GRIPPER[g]] >= 0.5)]
            _, _, up = _match(te, pe, 1)
            fp_ep += len(up)
        pooled["fp_episode_counts"].append(fp_ep)
        task_acc["fp_episode_counts"].append(fp_ep)
        ep_events["fp_tol1"] = fp_ep
        episodes_out[key] = {
            "task": task,
            "episode_key": meta[key]["episode_key"],
            "executed_steps": int(len(pred)),
            "grippers": ep_events,
        }

    def summarize_account(acc: dict[str, Any], include_events: bool = True) -> dict[str, Any]:
        matches_tol = {}
        for tol in TOLERANCES:
            tp, fp, fn = acc["matches_tol"][tol]
            matches_tol[str(tol)] = _f1(tp, fp, fn)
        fp_offsets = acc["fp_offsets"]
        n_fp = len(fp_offsets)
        boundary_count = sum(1 for off in fp_offsets if off < 2 or off >= horizon - 1)
        pred_offsets = acc["target_offsets"]
        pred_boundary = sum(1 for off in pred_offsets if off < 2 or off >= horizon - 1)
        pred_intervals = acc["pred_intervals"]
        target_intervals = acc["target_intervals"]

        def mean(values: list[float]) -> float | None:
            return float(np.mean(values)) if values else None

        def median(values: list[float]) -> float | None:
            return float(np.median(values)) if values else None

        out = {
            "episodes": acc["episodes"],
            "matches_by_tolerance": matches_tol,
            "target_events": acc["target_events"],
            "pred_events": acc["pred_events"],
            "episodes_with_false_alarm": acc["episodes_with_fp"],
            "episodes_with_true_positive": acc["episodes_with_tp"],
            "fp_per_episode_mean": mean(acc["fp_episode_counts"]),
            "fp_per_episode_max": max(acc["fp_episode_counts"]) if acc["fp_episode_counts"] else None,
            "first_any_event_error": {
                "mean": mean(acc["first_event_err"]),
                "median": median(acc["first_event_err"]),
                "abs_mean": float(np.mean(np.abs(acc["first_event_err"]))) if acc["first_event_err"] else None,
                "n": len(acc["first_event_err"]),
            },
            "first_close_error": {
                "mean": mean(acc["first_close_err"]),
                "median": median(acc["first_close_err"]),
                "abs_mean": float(np.mean(np.abs(acc["first_close_err"]))) if acc["first_close_err"] else None,
                "n": len(acc["first_close_err"]),
            },
            "tolerance8_timing": {
                "exact_within_1": acc["exact"],
                "early": acc["early"],
                "late": acc["late"],
                "early_over_4": acc["early_gt4"],
                "late_over_4": acc["late_gt4"],
                "matched": acc["matches_tol8"],
            },
            "false_alarm_block_offsets": {
                "n": n_fp,
                "at_block_start_first2_or_last1": boundary_count,
                "fraction": boundary_count / n_fp if n_fp else None,
                "uniform_3_over_H": 3.0 / horizon,
                "distribution": {
                    str(off): int(sum(1 for x in fp_offsets if x == off))
                    for off in range(horizon)
                },
            },
            "predicted_event_block_offsets": {
                "n": len(pred_offsets),
                "fraction_at_boundary": pred_boundary / len(pred_offsets) if pred_offsets else None,
            },
            "event_intervals": {
                "pred_n": len(pred_intervals),
                "pred_mean": mean(pred_intervals),
                "pred_median": median(pred_intervals),
                "pred_le2": int(sum(1 for x in pred_intervals if x <= 2)),
                "pred_le4": int(sum(1 for x in pred_intervals if x <= 4)),
                "target_n": len(target_intervals),
                "target_mean": mean(target_intervals),
                "target_median": median(target_intervals),
                "target_le2": int(sum(1 for x in target_intervals if x <= 2)),
                "target_le4": int(sum(1 for x in target_intervals if x <= 4)),
            },
            "side_confusion_events": acc["side_confusion"],
            "post_close_hold": {
                "matched_close_events": acc["post_close_matches"],
                "pred_closed_fraction_next4": mean(acc["post_close_hold_pred"]),
                "target_closed_fraction_next4": mean(acc["post_close_hold_target"]),
                "pred_reopen_within4_events": acc["post_close_reopen"],
            },
        }
        return out

    # pooled doesn't have per-side F1 by tolerance; recompute from per-task / global matches
    result = {
        "variant": variant,
        "split": split,
        "mode": mode,
        "horizon": horizon,
        "tolerances": list(TOLERANCES),
        "overall_matches_by_tolerance": {
            str(tol): _f1(*pooled["matches_tol"][tol]) for tol in TOLERANCES
        },
        "overall": summarize_account(pooled),
        "by_task": {task: summarize_account(acc) for task, acc in sorted(per_task.items())},
    }
    # per-side F1 by tolerance (collect directly from episodes; recompute quickly)
    side_totals = {name: {tol: [0, 0, 0] for tol in TOLERANCES} for name in SIDE_NAMES}
    for ep in episode_ids:
        key = str(ep)
        if key not in meta:
            continue
        pred = np.asarray(arrays[f"{prefix}_{ep}_pred"])
        target = np.asarray(arrays[f"{prefix}_{ep}_target"])
        prev = np.asarray(arrays[f"{prefix}_{ep}_prev"])
        prepend = 1 if prev.size == 14 else 0
        pred_full = np.concatenate([prev[None], pred], axis=0) if prepend else pred
        target_full = np.concatenate([prev[None], target], axis=0) if prepend else target
        for g, name in enumerate(SIDE_NAMES):
            te = [(s - prepend, t) for s, t in _events(target_full[:, GRIPPER[g]] >= 0.5)]
            pe = [(s - prepend, t) for s, t in _events(pred_full[:, GRIPPER[g]] >= 0.5)]
            for tol in TOLERANCES:
                matches, ut, up = _match(te, pe, tol)
                side_totals[name][tol][0] += len(matches)
                side_totals[name][tol][1] += len(up)
                side_totals[name][tol][2] += len(ut)
    result["by_side_matches_by_tolerance"] = {
        name: {str(tol): _f1(*side_totals[name][tol]) for tol in TOLERANCES}
        for name in SIDE_NAMES
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollout_json",
        default="experiments/robotwin_v2/results/mini_ablations/v22/p0/rollout_diagnostics.json",
    )
    parser.add_argument(
        "--trajectory_dir",
        default="experiments/robotwin_v2/results/mini_ablations/v22/p0/trajectories",
    )
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v22/p0/gripper_trajectory_diagnostics.json",
    )
    parser.add_argument("--variants", nargs="+", default=["B2_causal_relarm_no_language", "B3_causal_split_no_language"])
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--modes", nargs="+", default=["teacher_history", "self_history", "self_command"])
    parser.add_argument("--horizons", nargs="+", type=int, default=[16])
    args = parser.parse_args()
    rollout = json.loads(Path(args.rollout_json).read_text(encoding="utf-8"))
    output: dict[str, Any] = {"runs": {}}
    for variant in args.variants:
        for split in args.splits:
            npz_path = Path(args.trajectory_dir) / f"{variant}_{split}.npz"
            if not npz_path.exists():
                print(f"[gripper] missing {npz_path}")
                continue
            with np.load(npz_path) as arrays:
                keys = list(arrays.files)
            episode_ids = sorted(
                {
                    int(k.split("_")[-2])
                    for k in keys
                    if k.endswith("_pred") and k.startswith(f"{args.modes[0]}_H{args.horizons[0]}_")
                }
            )
            runs = rollout["variants"][variant]["splits"][split]["runs"]
            for mode in args.modes:
                for horizon in args.horizons:
                    if f"{mode}_H{horizon}" not in runs:
                        continue
                    key = f"{variant}/{split}/{mode}_H{horizon}"
                    print(f"[gripper] {key}", flush=True)
                    output["runs"][key] = analyze_run(
                        npz_path,
                        rollout,
                        variant=variant,
                        split=split,
                        mode=mode,
                        horizon=horizon,
                        episode_ids=episode_ids,
                    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
