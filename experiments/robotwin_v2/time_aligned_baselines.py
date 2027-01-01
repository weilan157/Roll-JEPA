"""Time-aligned expert-action persistence baselines for V2 offline metrics.

The original ``offline_baselines.py`` compared the model's next-action prediction
(t+32 observation -> t+32..t+63 action chunk) against repeating the *current*
expert action ``a_t``.  The model's next-action head actually sees the future
observation at t+32, so that baseline is time-misaligned.  This script reports:

- current-action persistence: repeat ``a_t`` and repeat ``a_{t-1}``;
- next-action old persistence: repeat ``a_t`` (kept for continuity);
- next-action time-aligned references: repeat ``a_{t+31}`` (previous command)
  and ``a_{t+32}`` (target-chunk start, privileged oracle).

All reference actions are expert actions; they are diagnostic lower bounds, not
deployable policies.  Metrics use the same training-split normalization and
weighted L1 (gripper 0.2) as the V2 evaluator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from .offline_baselines import _normalize, _weighted_l1_per_step
from .policy import load_robotwin_bounds

CHUNK = 32


def _score_frame(
    prediction_ref_raw: np.ndarray,
    target_rows: np.ndarray,
    valid_mask: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
) -> tuple[float, float, float | None] | None:
    if not bool(valid_mask.any()):
        return None
    prediction = np.tile(prediction_ref_raw, (CHUNK, 1))
    prediction_norm = _normalize(prediction, action_min, action_max)
    target_norm = _normalize(target_rows, action_min, action_max)
    normalized = _weighted_l1_per_step(prediction_norm, target_norm, 0.2)
    l1 = float(normalized[valid_mask].sum() / valid_mask.sum())
    raw = float(np.abs(prediction[valid_mask] - target_rows[valid_mask]).mean())
    mask16 = valid_mask & (np.arange(CHUNK) < 16)
    l1_16 = float(normalized[mask16].sum() / mask16.sum()) if bool(mask16.any()) else None
    return l1, raw, l1_16


def _mean_or_none(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"frames": 0}
    frame_l1 = sum(float(row["l1"]) for row in rows) / len(rows)
    frame_raw = sum(float(row["raw_mae"]) for row in rows) / len(rows)
    frame_l1_16 = [float(row["exec16_l1"]) for row in rows if row.get("exec16_l1") is not None]
    by_task: dict[str, list[dict[str, Any]]] = {}
    by_episode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)
        by_episode.setdefault(f"{row['task']}/{row['episode']}", []).append(row)
    task_means = {}
    for task, items in by_task.items():
        task_means[task] = {
            "frames": len(items),
            "l1": sum(float(item["l1"]) for item in items) / len(items),
            "raw_mae": sum(float(item["raw_mae"]) for item in items) / len(items),
            "exec16_l1": (
                sum(float(item["exec16_l1"]) for item in items if item.get("exec16_l1") is not None)
                / max(1, sum(1 for item in items if item.get("exec16_l1") is not None))
            ),
        }
    episode_means = {}
    for episode, items in by_episode.items():
        episode_means[episode] = {
            "frames": len(items),
            "l1": sum(float(item["l1"]) for item in items) / len(items),
            "raw_mae": sum(float(item["raw_mae"]) for item in items) / len(items),
            "exec16_l1": (
                sum(float(item["exec16_l1"]) for item in items if item.get("exec16_l1") is not None)
                / max(1, sum(1 for item in items if item.get("exec16_l1") is not None))
            ),
        }
    return {
        "frames": len(rows),
        "episodes": len(episode_means),
        "task_equal_l1": sum(item["l1"] for item in task_means.values()) / max(1, len(task_means)),
        "episode_equal_l1": sum(item["l1"] for item in episode_means.values())
        / max(1, len(episode_means)),
        "frame_weighted_l1": frame_l1,
        "frame_weighted_raw_mae": frame_raw,
        "frame_weighted_exec16_l1": _mean_or_none(frame_l1_16),
        "task_equal_exec16_l1": sum(item["exec16_l1"] for item in task_means.values())
        / max(1, len(task_means)),
        "episode_equal_exec16_l1": sum(item["exec16_l1"] for item in episode_means.values())
        / max(1, len(episode_means)),
        "by_task": task_means,
        "by_episode": episode_means,
    }


def evaluate_split(spec: Any, action_min: np.ndarray, action_max: np.ndarray) -> dict[str, Any]:
    index = json.loads(Path(spec.index_path).read_text())
    episodes = index["episodes"]
    vectors = np.memmap(spec.vectors_path, dtype=np.float32, mode="r").reshape(-1, 30)
    task_names = index["meta"]["task_names"]
    rows: dict[str, list[dict[str, Any]]] = {
        "current_persistence_a_t": [],
        "current_previous_action_a_tm1": [],
        "next_old_persistence_a_t": [],
        "next_previous_action_a_t+31": [],
        "next_target_start_oracle_a_t+32": [],
    }
    start = 0
    for episode_index, episode in enumerate(episodes):
        _, task_id, length = episode[0], int(episode[1]), int(episode[2])
        actions = np.asarray(vectors[start : start + length, :14], dtype=np.float64)
        task_name = str(task_names[task_id])
        start += length
        for t in range(length):
            # Current target chunk t..t+31.
            current_idx = t + np.arange(CHUNK)
            current_mask = current_idx < length
            current_target = actions[current_idx.clip(max=length - 1)]
            score = _score_frame(
                actions[t], current_target, current_mask, action_min, action_max
            )
            if score is not None:
                rows["current_persistence_a_t"].append(
                    {"task": task_name, "episode": episode_index, "l1": score[0], "raw_mae": score[1], "exec16_l1": score[2]}
                )
            if t >= 1:
                score = _score_frame(
                    actions[t - 1], current_target, current_mask, action_min, action_max
                )
                if score is not None:
                    rows["current_previous_action_a_tm1"].append(
                        {"task": task_name, "episode": episode_index, "l1": score[0], "raw_mae": score[1], "exec16_l1": score[2]}
                    )
            # Next target chunk t+32..t+63; only frames with at least one valid step.
            next_idx = t + 32 + np.arange(CHUNK)
            next_mask = next_idx < length
            if not bool(next_mask.any()):
                continue
            next_target = actions[next_idx.clip(max=length - 1)]
            for name, ref_idx in (
                ("next_old_persistence_a_t", t),
                ("next_previous_action_a_t+31", t + 31),
                ("next_target_start_oracle_a_t+32", t + 32),
            ):
                if ref_idx >= length:
                    continue
                score = _score_frame(
                    actions[ref_idx], next_target, next_mask, action_min, action_max
                )
                if score is not None:
                    rows[name].append(
                        {"task": task_name, "episode": episode_index, "l1": score[0], "raw_mae": score[1], "exec16_l1": score[2]}
                    )
    return {name: _summarize(items) for name, items in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="experiments/robotwin_v2/configs/robotwin_v2_mini.yaml"
    )
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v21/time_aligned_baselines.json",
    )
    args = parser.parse_args()
    config = OmegaConf.load(args.config)
    specs = OmegaConf.to_container(config.evaluation, resolve=True)
    bounds = load_robotwin_bounds(config.dataset.norm_stats_path)
    action_min = bounds["action_min"].numpy().astype(np.float64)
    action_max = bounds["action_max"].numpy().astype(np.float64)
    payload: dict[str, Any] = {
        "scope": (
            "Expert-action persistence references with training-split normalization and "
            "32-step weighted L1; these use expert action targets and are not deployable policies."
        ),
        "formula": "normalized weighted L1 (gripper 0.2), masked by valid 32-step targets",
        "splits": {},
    }
    for split in args.splits:
        print(f"[time-baseline] split={split}", flush=True)
        payload["splits"][split] = evaluate_split(
            OmegaConf.create(specs[split]), action_min, action_max
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
