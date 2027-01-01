"""Standalone offline evaluation for Roll-JEPA V2 checkpoints.

Example:
    .venv/bin/python -m experiments.robotwin_v2.eval_v2 \
        --checkpoint checkpoints/robotwin_v2/<run>/best.pt --split val

This reports held-out next-action / action-chunk / JEPA metrics on real
demonstrations.  It does not run the RoboTwin simulator and cannot report
closed-loop task success.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .checkpoint import load_v2_checkpoint
from .data import make_v2_dataset, v2_collate_fn
from .metrics import evaluate_policy, evaluation_config


def _copy_config(config: Any):
    if not OmegaConf.is_config(config):
        return OmegaConf.create(config)
    return OmegaConf.create(OmegaConf.to_container(config, resolve=True))


def _aggregate(by_task: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate task summaries with count weighting where well-defined."""
    action_weight = sum(int(item["valid_frames"]) for item in by_task.values())
    step_weight = sum(int(item["valid_action_steps"]) for item in by_task.values())
    total_frames = sum(int(item["frames"]) for item in by_task.values())
    result: dict[str, Any] = {
        "frames": total_frames,
        "valid_frames": action_weight,
        "valid_action_steps": step_weight,
        "action_normalized_weighted_l1": 0.0,
        "action_normalized_l1": 0.0,
        "action_raw_mae": 0.0,
        "action_arm_mae": 0.0,
        "action_gripper_mae": 0.0,
        "gripper_accuracy": 0.0,
        "pred_action_std": None,
        "target_action_std": None,
    }
    for item in by_task.values():
        result["action_normalized_weighted_l1"] += (
            item["action_normalized_weighted_l1"] * int(item["valid_frames"])
        )
        result["action_normalized_l1"] += (
            item["action_normalized_l1"] * int(item["valid_frames"])
        )
        result["action_raw_mae"] += item["action_raw_mae"] * int(item["valid_action_steps"])
        result["action_arm_mae"] += item["action_arm_mae"] * int(item["valid_action_steps"])
        result["action_gripper_mae"] += (
            item["action_gripper_mae"] * int(item["valid_action_steps"])
        )
        result["gripper_accuracy"] += (
            item["gripper_accuracy"] * int(item["valid_action_steps"])
        )
    if action_weight > 0:
        result["action_normalized_weighted_l1"] /= action_weight
        result["action_normalized_l1"] /= action_weight
    if step_weight > 0:
        for key in (
            "action_raw_mae",
            "action_arm_mae",
            "action_gripper_mae",
            "gripper_accuracy",
        ):
            result[key] /= step_weight

    next_items = [
        (item["next_action"], item["frames"])
        for item in by_task.values()
        if item.get("next_action") is not None
    ]
    if next_items:
        next_step_weight = sum(int(m["valid_action_steps"]) for m, _ in next_items)
        next_frame_weight = sum(int(m["valid_frames"]) for m, _ in next_items)
        next_result = {
            "valid_action_steps": next_step_weight,
            "valid_frames": next_frame_weight,
            "normalized_weighted_l1": 0.0,
            "normalized_l1": 0.0,
            "raw_mae": 0.0,
            "arm_mae": 0.0,
            "gripper_mae": 0.0,
            "gripper_accuracy": 0.0,
        }
        for item, _ in next_items:
            if next_frame_weight > 0:
                next_result["normalized_weighted_l1"] += (
                    item["normalized_weighted_l1"] * int(item["valid_frames"])
                )
                next_result["normalized_l1"] += (
                    item["normalized_l1"] * int(item["valid_frames"])
                )
            next_result["raw_mae"] += item["raw_mae"] * int(item["valid_action_steps"])
            next_result["arm_mae"] += item["arm_mae"] * int(item["valid_action_steps"])
            next_result["gripper_mae"] += (
                item["gripper_mae"] * int(item["valid_action_steps"])
            )
            next_result["gripper_accuracy"] += (
                item["gripper_accuracy"] * int(item["valid_action_steps"])
            )
        if next_frame_weight > 0:
            next_result["normalized_weighted_l1"] /= next_frame_weight
            next_result["normalized_l1"] /= next_frame_weight
        if next_step_weight > 0:
            for key in ("raw_mae", "arm_mae", "gripper_mae", "gripper_accuracy"):
                next_result[key] /= next_step_weight
        result["next_action"] = next_result
    else:
        result["next_action"] = None

    jepa_items = [item["jepa"] for item in by_task.values() if item.get("jepa") is not None]
    if jepa_items:
        valid = sum(int(item["valid_frames"]) for item in jepa_items)
        result["jepa"] = {
            "valid_frames": valid,
            "mse": sum(item["mse"] * int(item["valid_frames"]) for item in jepa_items) / valid,
            "cosine": sum(item["cosine"] * int(item["valid_frames"]) for item in jepa_items) / valid,
        }
    else:
        result["jepa"] = None
    return result


def _resolve_split(base_config: Any, split: str, tasks: list[str] | None):
    if split == "train":
        config = _copy_config(base_config)
        if tasks is None:
            configured = config.dataset.get("include_tasks", None)
            tasks = list(configured) if configured is not None else None
        if tasks is not None:
            OmegaConf.update(config, "dataset.include_tasks", list(tasks), merge=False)
        if tasks is None:
            probe = make_v2_dataset(config)
            tasks = list(probe.task_names)
        return config, list(tasks)
    config = evaluation_config(base_config, split)
    spec = config.evaluation[split]
    if tasks is None:
        tasks = list(spec.get("tasks") or config.dataset.get("include_tasks") or [])
    if not tasks:
        raise ValueError(f"No tasks specified for evaluation split {split!r}")
    return config, list(tasks)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    split: str = "val",
    tasks: list[str] | None = None,
    device: str = "cuda",
    config: Any | None = None,
    eval_config: Any | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    max_batches: int = 0,
) -> dict[str, Any]:
    started = time.perf_counter()
    policy, payload = load_v2_checkpoint(checkpoint_path, config=config, device=device)
    base_config = config if config is not None else payload.get("config")
    if base_config is None:
        raise ValueError("Checkpoint does not contain a config; pass config explicitly")
    base_config = _copy_config(base_config)
    if eval_config is not None:
        base_config = OmegaConf.merge(base_config, eval_config)
    split_config, task_names = _resolve_split(base_config, split, tasks)
    use_bf16 = torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()
    spec = (split_config.get("evaluation", {}) or {}).get(split, {}) if split != "train" else {}
    spec = dict(spec or {})
    batch = int(batch_size or spec.get("batch_size") or 4)
    workers = int(num_workers if num_workers is not None else spec.get("num_workers", 2))
    limit = int(max_batches or spec.get("max_batches") or 0)

    by_task: dict[str, Any] = {}
    for task_name in task_names:
        task_config = _copy_config(split_config)
        OmegaConf.update(task_config, "dataset.include_tasks", [task_name], merge=False)
        task_dataset = make_v2_dataset(task_config)
        loader = DataLoader(
            task_dataset,
            batch_size=batch,
            shuffle=False,
            num_workers=workers,
            pin_memory=bool(split_config.system.get("pin_memory", True)),
            drop_last=False,
            collate_fn=v2_collate_fn,
            persistent_workers=False,
            prefetch_factor=2 if workers > 0 else None,
        )
        metrics = evaluate_policy(
            policy,
            loader,
            task_config,
            device,
            use_bf16=use_bf16,
            max_batches=limit,
        )
        by_task[task_name] = metrics
        raw = metrics["action_raw_mae"]
        print(
            f"[{split}] {task_name}: frames={metrics['frames']} "
            f"action_l1={metrics['action_normalized_weighted_l1']:.5f} "
            f"raw_mae={raw:.5f}",
            flush=True,
        )

    overall = _aggregate(by_task)
    metadata = dict(payload.get("metadata") or {})
    result = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_global_step": payload.get("global_step"),
        "checkpoint_metadata": metadata,
        "split": split,
        "tasks": task_names,
        "batch_size": batch,
        "metrics": overall,
        "by_task": by_task,
        "elapsed_seconds": time.perf_counter() - started,
        "scope": "offline_demonstration_prediction; not closed-loop RoboTwin success",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--eval-config", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = OmegaConf.load(args.config) if args.config else None
    eval_config = OmegaConf.load(args.eval_config) if args.eval_config else None
    result = evaluate_checkpoint(
        args.checkpoint,
        split=args.split,
        tasks=args.tasks,
        device=args.device,
        config=config,
        eval_config=eval_config,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_batches,
    )
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        print(f"Wrote {output}")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
