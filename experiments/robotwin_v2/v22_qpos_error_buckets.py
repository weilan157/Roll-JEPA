"""V2.2 P1.4 no-retrain analysis: bucket B2/B3 errors by qpos replay error.

Uses the saved H=16 self_history trajectories (executed actions) and the raw
qpos replay endpose position-error arrays.  Each executed block is associated
with the qpos error at its block-start observation frame (the block's executed
indices start at that raw frame for both causal shift=1 and legacy shift=0).
Buckets: <=1 mm, 1-5 mm, 5-10 mm, >10 mm (max of left/right endpose pos error).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

GRIPPER = [6, 13]
BUCKETS = [(0.0, 1.0, "<=1mm"), (1.0, 5.0, "1-5mm"), (5.0, 10.0, "5-10mm"), (10.0, float("inf"), ">10mm")]


def _weighted_l1(pred: np.ndarray, target: np.ndarray, lo: np.ndarray, hi: np.ndarray, gw: float = 0.2) -> np.ndarray:
    pn = 2.0 * (pred - lo) / np.maximum(hi - lo, 1e-6) - 1.0
    tn = 2.0 * (target - lo) / np.maximum(hi - lo, 1e-6) - 1.0
    weights = np.ones(14, dtype=np.float64)
    weights[GRIPPER] = gw
    return (np.abs(pn - tn) * weights).sum(-1) / weights.sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout_json", default="experiments/robotwin_v2/results/mini_ablations/v22/p0/rollout_diagnostics.json")
    parser.add_argument("--trajectory_dir", default="experiments/robotwin_v2/results/mini_ablations/v22/p0/trajectories")
    parser.add_argument("--qpos_root", default="data/robotwin_v2_qpos/raw")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--output", default="experiments/robotwin_v2/results/mini_ablations/v22/p0/qpos_error_buckets.json")
    parser.add_argument("--variants", nargs="+", default=["B2_causal_relarm_no_language", "B3_causal_split_no_language"])
    parser.add_argument("--modes", nargs="+", default=["self_history"])
    parser.add_argument("--horizon", type=int, default=16)
    args = parser.parse_args()
    rollout = json.loads(Path(args.rollout_json).read_text(encoding="utf-8"))
    stats = json.loads((Path(args.data_root) / "robotwin_v2_cache_train" / "robotwin_stats.json").read_text())["robotwin2"]["action"]
    lo = np.asarray(stats["min"], dtype=np.float64)
    hi = np.asarray(stats["max"], dtype=np.float64)
    out: dict[str, Any] = {"buckets": [b[2] for b in BUCKETS], "runs": {}}
    for variant in args.variants:
        for split in ("val", "blind"):
            episodes = json.loads((Path(args.data_root) / f"robotwin_v2_raw_cache_{split}" / "episodes.json").read_text())["episodes"]
            npz_path = Path(args.trajectory_dir) / f"{variant}_{split}.npz"
            if not npz_path.exists():
                continue
            arrays = np.load(npz_path)
            for mode in args.modes:
                prefix = f"{mode}_H{args.horizon}"
                run = rollout["variants"][variant]["splits"][split]["runs"].get(prefix)
                if run is None:
                    continue
                meta = run["episode_meta"]
                bucket_steps = {label: 0 for _, _, label in BUCKETS}
                bucket_sum = {label: 0.0 for _, _, label in BUCKETS}
                block_counts = {label: 0 for _, _, label in BUCKETS}
                qerrs_seen = []
                for ep_key, ep_meta in meta.items():
                    ep = int(ep_key)
                    rel = episodes[ep][0]
                    parts = rel.split("/")
                    npz_file = Path(args.qpos_root) / parts[0] / parts[1] / (Path(rel).stem + ".npz")
                    if not npz_file.exists():
                        continue
                    with np.load(npz_file, allow_pickle=False) as q:
                        qerr = np.maximum(
                            np.asarray(q["endpose_left_pos_err"], dtype=np.float64),
                            np.asarray(q["endpose_right_pos_err"], dtype=np.float64),
                        ) * 1000.0
                    pred = np.asarray(arrays[f"{prefix}_{ep}_pred"], dtype=np.float64)
                    target = np.asarray(arrays[f"{prefix}_{ep}_target"], dtype=np.float64)
                    boundaries = [int(x) for x in ep_meta.get("boundaries", [])]
                    starts = [0] + boundaries
                    ends = starts[1:] + [len(pred)]
                    for start, end in zip(starts, ends):
                        if start >= len(qerr) or end <= start:
                            continue
                        err_mm = float(qerr[start])
                        qerrs_seen.append(err_mm)
                        label = next(b[2] for b in BUCKETS if b[0] <= err_mm < b[1])
                        step_l1 = _weighted_l1(pred[start:end], target[start:end], lo, hi)
                        bucket_steps[label] += int(end - start)
                        bucket_sum[label] += float(step_l1.sum())
                        block_counts[label] += 1
                total_steps = sum(bucket_steps.values())
                summary = {
                    "total_executed_steps": total_steps,
                    "exec_all_l1": sum(bucket_sum.values()) / max(1, total_steps),
                    "qpos_error_mm": {
                        "blocks": len(qerrs_seen),
                        "mean": float(np.mean(qerrs_seen)) if qerrs_seen else None,
                        "p50": float(np.percentile(qerrs_seen, 50)) if qerrs_seen else None,
                        "p90": float(np.percentile(qerrs_seen, 90)) if qerrs_seen else None,
                        "p99": float(np.percentile(qerrs_seen, 99)) if qerrs_seen else None,
                        "max": float(np.max(qerrs_seen)) if qerrs_seen else None,
                    },
                    "by_bucket": {
                        label: {
                            "blocks": block_counts[label],
                            "steps": bucket_steps[label],
                            "step_share": bucket_steps[label] / max(1, total_steps),
                            "exec_all_l1": bucket_sum[label] / max(1, bucket_steps[label]),
                        }
                        for _, _, label in BUCKETS
                    },
                }
                key = f"{variant}/{split}/{prefix}"
                out["runs"][key] = summary
                print(
                    f"{variant[:2]} {split:5s} {prefix}: steps={total_steps} qpos-blocks={len(qerrs_seen)} "
                    f"mean_err={summary['qpos_error_mm']['mean']:.2f}mm p90={summary['qpos_error_mm']['p90']:.2f}mm | "
                    + " ".join(f"{label}:{summary['by_bucket'][label]['steps']}({summary['by_bucket'][label]['exec_all_l1']:.4f})" for _, _, label in BUCKETS),
                    flush=True,
                )
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
