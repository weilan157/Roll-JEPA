"""P1.5 diagnostic baselines: Exec16, Active-motion L1, Delta Action L1.

Computes the same extra diagnostics added to detailed_eval for the deterministic
baselines (persistence and copy-current-state) in both time protocols:

- ``legacy_retained``: observations/states at retained frame t, target actions
  a_t..a_{t+31}; history reference is a_{t-1}.
- ``raw_causal``: observations/states at raw row t, target actions
  a_{t+1}..a_{t+32}; history reference is a_t.

Metrics follow detailed_eval: normalized weighted L1 (arm weight 1, gripper 0.2,
normalized by 12.4), Exec16 over masked steps 0..15; Delta Action L1 is the
weighted L1 of first differences P_k-P_{k-1} vs a_k-a_{k-1} (k=0 uses the last
executed command; masked when no history); Active-motion L1 is Exec16 error
restricted to steps whose expert motion weighted L1 exceeds 0.01.  Frame-weighted
means are over all frames with at least one valid step for that metric.

Action min/max bounds always come from the training split stats (matching model
training/evaluation); per-split val/blind bounds must not be used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

CHUNK = 32
EXEC = 16
GRIPPER = [6, 13]
ACTIVE_THRESHOLD = 0.01
SPLITS = ("train", "val", "blind")


def _normalize(values: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return 2.0 * (values - lo) / np.maximum(hi - lo, 1e-6) - 1.0


def _weighted_l1(pred: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (np.abs(pred - target) * weights).sum(-1) / weights.sum()


def _split_data(split: str, protocol: str, data_root: Path) -> dict[str, Any]:
    prefix = "robotwin_v2_cache_" if protocol == "legacy_retained" else "robotwin_v2_raw_cache_"
    cache_dir = data_root / f"{prefix}{split}"
    index = json.loads((cache_dir / "episodes.json").read_text())
    # Match model training/evaluation: action bounds always come from the
    # training split (val/blind stats differ and must not be used here).
    stats = json.loads(
        (data_root / "robotwin_v2_cache_train" / "robotwin_stats.json").read_text()
    )["robotwin2"]
    lo = np.asarray(stats["action"]["min"], dtype=np.float64)
    hi = np.asarray(stats["action"]["max"], dtype=np.float64)
    vectors = np.memmap(cache_dir / "action_state.f32", dtype=np.float32, mode="r").reshape(-1, 30)
    qpos = np.memmap(cache_dir / "qpos_state.f32", dtype=np.float32, mode="r").reshape(-1, 14)
    return {
        "episodes": index["episodes"],
        "vectors": vectors,
        "qpos": qpos,
        "lo": lo,
        "hi": hi,
    }


def _evaluate_protocol(split: str, protocol: str, data_root: Path) -> dict[str, Any]:
    data = _split_data(split, protocol, data_root)
    episodes = data["episodes"]
    vectors = data["vectors"]
    qpos = data["qpos"]
    lo, hi = data["lo"], data["hi"]
    weights = np.ones(14, dtype=np.float64)
    weights[GRIPPER] = 0.2
    rows: dict[str, list[dict[str, float]]] = {
        "persistence_current_action": [],
        "copy_state_cmd_gripper": [],
        "copy_measured_state": [],
    }
    start = 0
    offset = 0 if protocol == "legacy_retained" else 1
    for episode in episodes:
        length = int(episode[2])
        actions_raw = np.asarray(vectors[start : start + length, :14], dtype=np.float64)
        state_raw = np.asarray(vectors[start : start + length, 14:30], dtype=np.float64)
        qpos_raw = np.asarray(qpos[start : start + length], dtype=np.float64)
        copy_cmd = qpos_raw.copy()
        copy_cmd[:, [6, 13]] = state_raw[:, [7, 15]]  # endpose gripper command fields
        copy_measured = qpos_raw.copy()
        start += length
        for t in range(length):
            target_idx = t + offset + np.arange(CHUNK)
            mask = target_idx < length
            target_raw = actions_raw[np.minimum(target_idx, length - 1)]
            target_norm = _normalize(target_raw, lo, hi)
            # History reference for delta metrics: a_{t+offset-1}.  For raw
            # causal (offset=1) t=0 has previous a_0 (valid); legacy retained
            # (offset=0) has no previous command at t=0.
            previous_index = t + offset - 1
            prev_available = previous_index >= 0
            previous_norm = (
                _normalize(actions_raw[previous_index], lo, hi)
                if prev_available
                else np.zeros(14)
            )
            target_prev_norm = np.concatenate([previous_norm[None], target_norm[:-1]], axis=0)
            target_motion = _weighted_l1(target_norm, target_prev_norm, weights)
            motion_valid = mask.copy()
            motion_valid[0] = motion_valid[0] and prev_available
            mask16 = mask & (np.arange(CHUNK) < EXEC)
            mask16_motion = mask16 & motion_valid
            active = mask16_motion & (target_motion > ACTIVE_THRESHOLD)
            predictions = {
                "persistence_current_action": actions_raw[t],
                "copy_state_cmd_gripper": copy_cmd[t],
                "copy_measured_state": copy_measured[t],
            }
            for name, pred_raw in predictions.items():
                pred_norm = _normalize(pred_raw, lo, hi)
                pred_rows = np.tile(pred_norm, (CHUNK, 1))
                step_l1 = _weighted_l1(pred_rows, target_norm, weights)
                if mask16.sum() > 0:
                    exec16 = float((step_l1 * mask16).sum() / mask16.sum())
                else:
                    exec16 = None
                if mask16_motion.sum() > 0:
                    pred_prev_norm = np.concatenate([previous_norm[None], pred_rows[:-1]], axis=0)
                    pred_motion = _weighted_l1(pred_rows, pred_prev_norm, weights)
                    target_delta = target_norm - target_prev_norm
                    pred_delta = pred_rows - pred_prev_norm
                    delta_err = _weighted_l1(pred_delta, target_delta, weights)
                    delta16 = float((delta_err * mask16_motion).sum() / mask16_motion.sum())
                else:
                    delta16 = None
                if active.sum() > 0:
                    active16 = float((step_l1 * active).sum() / active.sum())
                else:
                    active16 = None
                rows[name].append(
                    {
                        "exec16_l1": exec16,
                        "delta16_l1": delta16,
                        "active16_l1": active16,
                        "motion16_mean": (
                            float((target_motion * mask16_motion).sum() / mask16_motion.sum())
                            if mask16_motion.sum() > 0
                            else None
                        ),
                        "active16_fraction": (
                            float(active.sum() / max(1, mask16_motion.sum()))
                            if mask16_motion.sum() > 0
                            else None
                        ),
                        "active16_any": int(active.sum() > 0),
                    }
                )

    def aggregate(items: list[dict[str, float]]) -> dict[str, Any]:
        def mean(key: str) -> float | None:
            vals = [float(item[key]) for item in items if item.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        return {
            "frames": len(items),
            "exec16_l1": mean("exec16_l1"),
            "delta16_l1": mean("delta16_l1"),
            "active16_l1": mean("active16_l1"),
            "motion16_mean": mean("motion16_mean"),
            "active16_fraction": mean("active16_fraction"),
            "share_windows_with_active_motion": mean("active16_any"),
        }

    # Report numeric values for persistence rows based on the proper baseline
    # prediction: for legacy_retained a_t is the current expert action; for
    # raw_causal a_t is the current/last executed command (both handled above).
    combined = {
        "protocol": protocol,
        "action_bounds": "train",
        "active_motion_threshold": ACTIVE_THRESHOLD,
        "baselines": {name: aggregate(items) for name, items in rows.items()},
        "note": (
            "Persistence repeats the current command a_t (legacy: target row t; causal: "
            "last executed a_t). Copy-state repeats measured qpos arms and either the "
            "endpose gripper command or the measured gripper norm. Expert action targets "
            "are used; these are diagnostic references, not deployable policies."
        ),
    }
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", default="data")
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v21/p15/protocol_metric_baselines.json",
    )
    args = parser.parse_args()
    data_root = Path(args.data_root)
    payload: dict[str, Any] = {"splits": {}}
    for split in SPLITS:
        payload["splits"][split] = {}
        for protocol in ("legacy_retained", "raw_causal"):
            print(f"[baselines] {split} {protocol}", flush=True)
            payload["splits"][split][protocol] = _evaluate_protocol(split, protocol, data_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
