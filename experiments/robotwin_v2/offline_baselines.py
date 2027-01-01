"""Trivial offline baselines for the V2 mini-benchmark action metrics.

These baselines operate on cached action chunks only (no images, no model) and
use the same training-split normalization bounds and 32-step masks as
``metrics.evaluate_policy``.  They help interpret the absolute level of the
offline action L1 / raw MAE reported for V2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .policy import load_robotwin_bounds

ARM_DIMS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIPPER_DIMS = [6, 13]
CHUNK = 32


def _normalize(values: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    return 2.0 * (values - minimum) / np.maximum(maximum - minimum, 1e-6) - 1.0


def _denormalize(values: np.ndarray, minimum: np.ndarray, maximum: np.ndarray) -> np.ndarray:
    return (values + 1.0) * 0.5 * np.maximum(maximum - minimum, 1e-6) + minimum


def _weighted_l1_per_step(
    prediction: np.ndarray, target: np.ndarray, gripper_weight: float = 0.2
) -> np.ndarray:
    errors = np.abs(prediction - target)
    weights = np.ones(14, dtype=np.float64)
    weights[GRIPPER_DIMS] = gripper_weight
    return (errors * weights).sum(-1) / weights.sum()


def _chunk_metrics(
    predicted_norm: np.ndarray,
    target_raw: np.ndarray,
    mask: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
) -> dict[str, float]:
    """Aggregate one frame's chunk metrics."""
    target_norm = _normalize(target_raw, action_min, action_max)
    weighted = _weighted_l1_per_step(predicted_norm, target_norm, 0.2)
    steps = int(mask.sum())
    raw_pred = _denormalize(predicted_norm, action_min, action_max)
    raw_error = np.abs(raw_pred - target_raw)
    masked = mask[:, None]
    raw_sum = float((raw_error * masked).sum())
    arm_sum = float((raw_error[:, ARM_DIMS] * masked).sum())
    grip_sum = float((raw_error[:, GRIPPER_DIMS] * masked).sum())
    grip_pred = raw_pred[:, GRIPPER_DIMS] >= 0.5
    grip_true = target_raw[:, GRIPPER_DIMS] >= 0.5
    grip_correct = float(((grip_pred == grip_true) * masked).sum())
    return {
        "valid_frames": int(steps > 0),
        "weighted_l1_sum": float(weighted[mask].sum() / max(1, steps)) if steps > 0 else 0.0,
        "raw_sum": raw_sum,
        "arm_sum": arm_sum,
        "grip_sum": grip_sum,
        "grip_correct": grip_correct,
        "steps": steps,
    }


def _aggregate(frames: list[dict[str, float]]) -> dict[str, float]:
    valid_frames = sum(frame["valid_frames"] for frame in frames)
    steps = sum(frame["steps"] for frame in frames)
    return {
        "frames": len(frames),
        "valid_frames": valid_frames,
        "valid_action_steps": steps,
        "action_normalized_weighted_l1": sum(frame["weighted_l1_sum"] for frame in frames)
        / max(1, valid_frames),
        "action_raw_mae": sum(frame["raw_sum"] for frame in frames) / max(1, steps * 14),
        "action_arm_mae": sum(frame["arm_sum"] for frame in frames) / max(1, steps * len(ARM_DIMS)),
        "action_gripper_mae": sum(frame["grip_sum"] for frame in frames)
        / max(1, steps * len(GRIPPER_DIMS)),
        "gripper_accuracy": sum(frame["grip_correct"] for frame in frames)
        / max(1, steps * len(GRIPPER_DIMS)),
    }


def _load_split(spec: Any) -> tuple[list[Any], np.ndarray, np.ndarray]:
    index = json.loads(Path(spec.index_path).read_text())
    episodes = index["episodes"]
    vectors = np.memmap(spec.vectors_path, dtype=np.float32, mode="r").reshape(-1, 30)
    return episodes, vectors, np.asarray(index["meta"]["task_names"])


def _evaluate_split(
    spec: Any,
    *,
    train_mean_norm: np.ndarray,
    action_min: np.ndarray,
    action_max: np.ndarray,
) -> dict[str, Any]:
    episodes, vectors, task_names = _load_split(spec)
    methods = {
        "train_mean": {"current": [], "next": []},
        "zero_normalized": {"current": [], "next": []},
        "current_action_persistence": {"current": [], "next": []},
    }
    by_task: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        "train_mean": {},
        "zero_normalized": {},
        "current_action_persistence": {},
    }
    start = 0
    for episode in episodes:
        rel, task_id, length = episode[0], int(episode[1]), int(episode[2])
        actions = np.asarray(vectors[start : start + length, :14], dtype=np.float64)
        task_name = str(task_names[task_id])
        start += length
        for t in range(length):
            indices = t + np.arange(64)
            valid = indices < length
            clipped = np.minimum(indices, length - 1)
            chunk = actions[clipped]  # [64,14] raw
            current_raw = actions[t]
            current_target = chunk[:CHUNK]
            current_mask = valid[:CHUNK]
            next_target = chunk[CHUNK:]
            next_mask = valid[CHUNK:]
            preds = {
                "train_mean": np.tile(train_mean_norm, (CHUNK, 1)),
                "zero_normalized": np.zeros((CHUNK, 14), dtype=np.float64),
                "current_action_persistence": np.tile(
                    _normalize(current_raw, action_min, action_max), (CHUNK, 1)
                ),
            }
            for name, prediction in preds.items():
                methods[name]["current"].append(
                    _chunk_metrics(prediction, current_target, current_mask, action_min, action_max)
                )
                methods[name]["next"].append(
                    _chunk_metrics(prediction, next_target, next_mask, action_min, action_max)
                )
                task_bucket = by_task[name].setdefault(task_name, {"current": [], "next": []})
                task_bucket["current"].append(methods[name]["current"][-1])
                task_bucket["next"].append(methods[name]["next"][-1])
    result: dict[str, Any] = {"by_task": {}, "methods": {}}
    for name in methods:
        result["methods"][name] = {
            "action_chunk": _aggregate(methods[name]["current"]),
            "next_action_chunk": _aggregate(methods[name]["next"]),
        }
        result["by_task"][name] = {
            task: {
                "action_chunk": _aggregate(bucket["current"]),
                "next_action_chunk": _aggregate(bucket["next"]),
            }
            for task, bucket in by_task[name].items()
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default="experiments/robotwin_v2/configs/robotwin_v2_mini.yaml"
    )
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/offline_baselines.json",
    )
    args = parser.parse_args()
    from omegaconf import OmegaConf

    config = OmegaConf.load(args.config)
    split_specs = OmegaConf.to_container(config.evaluation, resolve=True)
    bounds = load_robotwin_bounds(config.dataset.norm_stats_path)
    action_min = bounds["action_min"].numpy().astype(np.float64)
    action_max = bounds["action_max"].numpy().astype(np.float64)
    train_vectors = np.memmap(
        config.dataset.vectors_path, dtype=np.float32, mode="r"
    ).reshape(-1, 30)
    train_mean_raw = np.asarray(train_vectors[:, :14], dtype=np.float64).mean(axis=0)
    train_mean_norm = _normalize(train_mean_raw, action_min, action_max)

    payload: dict[str, Any] = {
        "scope": (
            "Trivial action-chunk baselines on cached targets using training-split "
            "normalization bounds; not a policy and not closed-loop success."
        ),
        "time_alignment_warning": (
            "next_action_chunk in this legacy file repeats a_t and is NOT time-aligned "
            "with V2's next-action head, which receives the future observation at t+32. "
            "Use v21/time_aligned_baselines.json for time-aligned persistence references."
        ),
        "metric": "same masked 32-step chunk metrics as metrics.evaluate_policy",
        "normalization": "training-split action min/max",
        "train_mean_action_raw": [float(value) for value in train_mean_raw],
        "train_frames": int(train_vectors.shape[0]),
        "splits": {},
    }
    for split in args.splits:
        spec = OmegaConf.create(split_specs[split])
        print(f"[baseline] split={split}", flush=True)
        payload["splits"][split] = _evaluate_split(
            spec,
            train_mean_norm=train_mean_norm,
            action_min=action_min,
            action_max=action_max,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()
