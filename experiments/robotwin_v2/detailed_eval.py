"""Detailed, time-aware offline evaluation for Roll-JEPA V2 (V2.1 P0).

Reports metrics beyond the original aggregate action L1:

- frame-weighted, task-equal and episode-equal action metrics;
- execution-prefix errors at 1/4/8/16/32 steps (the policy executes 16 steps);
- separate raw MAE for left arm, right arm and grippers;
- gripper open/close transition precision/recall/F1 and timing error;
- per-task breakdown.

All metrics are offline demonstration-prediction metrics.  This script does not
run RoboTwin and does not claim closed-loop success.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .checkpoint import load_v2_checkpoint
from .data import make_v2_dataset, v2_collate_fn
from .metrics import evaluation_config
from .train_v2 import prepare_batch

CHUNK = 32
PREFIXES = (1, 4, 8, 16, 32)
EXEC_HORIZON = 16
ARM_LEFT = [0, 1, 2, 3, 4, 5]
ARM_RIGHT = [7, 8, 9, 10, 11, 12]
GRIPPER = [6, 13]


def _event_counts(
    target_open: np.ndarray, pred_open: np.ndarray, mask: np.ndarray, tolerance: int = 1
) -> dict[str, float]:
    """Greedy ±tolerance transition matching for one gripper over one frame."""
    counts = {"tp": 0, "fp": 0, "fn": 0, "timing_abs": 0.0, "matched": 0}
    valid_steps = int(mask.sum())
    if valid_steps < 2:
        return counts
    target_states = target_open[:valid_steps]
    pred_states = pred_open[:valid_steps]

    def transitions(states: np.ndarray) -> list[tuple[int, int]]:
        events = []
        for step in range(1, len(states)):
            if states[step] != states[step - 1]:
                # 0 = close (open -> closed), 1 = open (closed -> open)
                event_type = 1 if states[step] else 0
                events.append((step, event_type))
        return events

    target_events = transitions(target_states)
    pred_events = transitions(pred_states)
    used: set[int] = set()
    for target_step, target_type in target_events:
        candidates = [
            index
            for index, (pred_step, pred_type) in enumerate(pred_events)
            if index not in used
            and pred_type == target_type
            and abs(pred_step - target_step) <= tolerance
        ]
        if candidates:
            best = min(candidates, key=lambda index: abs(pred_events[index][0] - target_step))
            used.add(best)
            counts["tp"] += 1
            counts["matched"] += 1
            counts["timing_abs"] += float(abs(pred_events[best][0] - target_step))
        else:
            counts["fn"] += 1
    counts["fp"] = len(pred_events) - len(used)
    return counts


def _event_f1(totals: dict[str, float]) -> dict[str, Any]:
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall = tp / (tp + fn) if tp + fn > 0 else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_events": int(totals["matched"]),
        "mean_abs_timing_error": (
            totals["timing_abs"] / totals["matched"] if totals["matched"] > 0 else None
        ),
    }


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _group_means(records: list[dict[str, Any]], key: str) -> dict[str, float | None]:
    by_task: dict[str, list[float]] = {}
    by_episode: dict[str, list[float]] = {}
    for record in records:
        value = record.get(key)
        if value is None:
            continue
        by_task.setdefault(record["task"], []).append(float(value))
        by_episode.setdefault(f"{record['task']}/{record['episode']}", []).append(float(value))
    task_means = {task: _mean(values) for task, values in by_task.items()}
    episode_means = {episode: _mean(values) for episode, values in by_episode.items()}
    return {
        "frame_weighted": _mean([value for values in by_task.values() for value in values]),
        "task_equal": _mean([value for value in task_means.values() if value is not None]),
        "episode_equal": _mean([value for value in episode_means.values() if value is not None]),
        "by_task": task_means,
        "by_episode": episode_means,
    }


def _episode_mapping(dataset: Any) -> tuple[list[int], list[str]]:
    base = dataset.base_dataset
    ends = np.asarray(base.ends)
    base_indices = (
        np.asarray(dataset.indices)
        if getattr(dataset, "indices", None) is not None
        else np.arange(len(base))
    )
    episode_ids = np.searchsorted(ends, base_indices, side="right")
    task_names = list(base.task_names)
    tasks = [task_names[int(base.episodes[int(ep)][1])] for ep in episode_ids]
    return [int(ep) for ep in episode_ids], tasks


def evaluate_task(
    policy: Any,
    task_config: Any,
    task: str,
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    use_bf16: bool,
    max_batches: int = 0,
) -> dict[str, Any]:
    dataset = make_v2_dataset(task_config)
    episode_ids, task_labels = _episode_mapping(dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=v2_collate_fn,
        persistent_workers=False,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    records: list[dict[str, Any]] = []
    event_totals = {
        "left": {"tp": 0, "fp": 0, "fn": 0, "timing_abs": 0.0, "matched": 0},
        "right": {"tp": 0, "fp": 0, "fn": 0, "timing_abs": 0.0, "matched": 0},
    }
    cursor = 0
    batches = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            batch_size_actual = len(batch["task_id"])
            inputs = prepare_batch(batch, policy, task_config, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                predict_keys = (
                    "pixel_values",
                    "state",
                    "role_input_ids",
                    "role_attention_mask",
                    "field_ids",
                    "pixel_attention_mask",
                    "spatial_shapes",
                    "phrase_embeddings",
                    "previous_action",
                    "previous_action_mask",
                    "current_qpos",
                )
                output = policy.predict(
                    **{key: inputs[key] for key in predict_keys if key in inputs}
                )
            prediction_norm = output["action"].detach().float()
            target_raw = inputs["action_sequence"].detach().float()
            mask = inputs["action_mask"].detach().bool()
            prediction_raw = policy.denormalize_action(prediction_norm).float()
            target_norm = policy.normalize_action(target_raw).float()
            errors_norm = (prediction_norm - target_norm).abs()
            weights = torch.ones(14, device=errors_norm.device, dtype=torch.float32)
            weights[GRIPPER] = policy.gripper_loss_weight
            weight_sum = weights.sum()
            step_l1 = (errors_norm * weights).sum(dim=-1) / weight_sum
            errors_raw = (prediction_raw - target_raw).abs()
            mask_f = mask.float()
            counts = mask_f.sum(dim=1).clamp_min(1.0)
            step_indices = torch.arange(CHUNK, device=mask.device).unsqueeze(0)
            mask16 = mask & (step_indices < EXEC_HORIZON)
            counts16 = mask16.float().sum(dim=1).clamp_min(1.0)
            # P1.5 diagnostics: action-change (delta) error and active-motion error.
            # The reference command for k=0 is the last executed command (history);
            # if it is unavailable (t=0) step 0 is excluded from these two metrics.
            if "previous_action" in inputs and "previous_action_mask" in inputs:
                prev_raw = inputs["previous_action"].detach().float()
                prev_norm = policy.normalize_action(prev_raw).float()
                prev_available = inputs["previous_action_mask"].detach().bool()
            else:
                prev_raw = torch.zeros(
                    batch_size_actual, 14, dtype=torch.float32, device=prediction_norm.device
                )
                prev_norm = policy.normalize_action(prev_raw).float()
                prev_available = torch.zeros(
                    batch_size_actual, dtype=torch.bool, device=prediction_norm.device
                )
            target_prev = torch.cat([prev_norm.unsqueeze(1), target_norm[:, :-1]], dim=1)
            pred_prev = torch.cat([prev_norm.unsqueeze(1), prediction_norm[:, :-1]], dim=1)
            motion_valid = mask.clone()
            motion_valid[:, 0] = motion_valid[:, 0] & prev_available
            target_motion = (
                (target_norm - target_prev).abs() * weights
            ).sum(dim=-1) / weight_sum
            pred_motion = (
                (prediction_norm - pred_prev).abs() * weights
            ).sum(dim=-1) / weight_sum
            delta_step_err = (
                ((prediction_norm - pred_prev) - (target_norm - target_prev)).abs() * weights
            ).sum(dim=-1) / weight_sum
            active_threshold = 0.01
            active_step = motion_valid & (target_motion > active_threshold)
            mask16_motion = mask16 & motion_valid
            mask16_active = mask16 & active_step
            motion16_counts = mask16_motion.float().sum(dim=1)
            active16_counts = mask16_active.float().sum(dim=1)
            delta16 = (delta_step_err * mask16_motion.float()).sum(dim=1) / motion16_counts.clamp_min(1.0)
            active16 = (step_l1 * mask16_active.float()).sum(dim=1) / active16_counts.clamp_min(1.0)
            motion16_mean = (target_motion * mask16_motion.float()).sum(dim=1) / motion16_counts.clamp_min(1.0)
            active16_fraction = active16_counts / motion16_counts.clamp_min(1.0)

            def _raw_group_sum(dim_indices: list[int], active_mask: torch.Tensor) -> torch.Tensor:
                active = active_mask.float().unsqueeze(-1)
                return (errors_raw[..., dim_indices] * active).sum(dim=(1, 2))

            frame_l1 = (step_l1 * mask_f).sum(dim=1) / counts
            frame_raw = (errors_raw * mask_f.unsqueeze(-1)).sum(dim=(1, 2)) / (counts * 14)
            arm_l = _raw_group_sum(ARM_LEFT, mask) / (counts * len(ARM_LEFT))
            arm_r = _raw_group_sum(ARM_RIGHT, mask) / (counts * len(ARM_RIGHT))
            grip = _raw_group_sum(GRIPPER, mask) / (counts * len(GRIPPER))
            arm_l16 = _raw_group_sum(ARM_LEFT, mask16) / (counts16 * len(ARM_LEFT))
            arm_r16 = _raw_group_sum(ARM_RIGHT, mask16) / (counts16 * len(ARM_RIGHT))
            grip16 = _raw_group_sum(GRIPPER, mask16) / (counts16 * len(GRIPPER))
            raw16 = (errors_raw * mask16.float().unsqueeze(-1)).sum(dim=(1, 2)) / (counts16 * 14)

            prefix_values: dict[str, dict[str, list[float | None]]] = {
                str(k): {"l1": [], "raw": []} for k in PREFIXES
            }
            for k in PREFIXES:
                prefix_mask = mask & (step_indices < k)
                prefix_counts = prefix_mask.float().sum(dim=1)
                valid = prefix_counts > 0
                for i in range(batch_size_actual):
                    if not bool(valid[i]):
                        prefix_values[str(k)]["l1"].append(None)
                        prefix_values[str(k)]["raw"].append(None)
                        continue
                    denom = float(prefix_counts[i])
                    prefix_values[str(k)]["l1"].append(
                        float(((step_l1[i] * prefix_mask[i].float()).sum()) / denom)
                    )
                    prefix_values[str(k)]["raw"].append(
                        float(
                            (errors_raw[i] * prefix_mask[i].float().unsqueeze(-1)).sum()
                            / (denom * 14)
                        )
                    )

            target_open = target_raw[..., GRIPPER] >= 0.5
            pred_open = prediction_raw[..., GRIPPER] >= 0.5
            target_open_np = target_open.cpu().numpy()
            pred_open_np = pred_open.cpu().numpy()
            mask_np = mask.cpu().numpy()
            for i in range(batch_size_actual):
                ep_id = episode_ids[cursor + i]
                task_name = task_labels[cursor + i]
                if task_name != task:
                    # Filtering should keep one task; guard against misfiltering.
                    task_name = task
                frame_events = {}
                for gripper_index, gripper_name in enumerate(("left", "right")):
                    counts_i = _event_counts(
                        target_open_np[i, :, gripper_index],
                        pred_open_np[i, :, gripper_index],
                        mask_np[i],
                    )
                    for key in ("tp", "fp", "fn", "matched"):
                        event_totals[gripper_name][key] += counts_i[key]
                    event_totals[gripper_name]["timing_abs"] += counts_i["timing_abs"]
                    frame_events[gripper_name] = counts_i
                record: dict[str, Any] = {
                    "task": task_name,
                    "episode": ep_id,
                    "l1": float(frame_l1[i]),
                    "raw": float(frame_raw[i]),
                    "arm_left": float(arm_l[i]),
                    "arm_right": float(arm_r[i]),
                    "gripper": float(grip[i]),
                    "arm_left16": float(arm_l16[i]),
                    "arm_right16": float(arm_r16[i]),
                    "gripper16": float(grip16[i]),
                    "raw16": float(raw16[i]),
                    "delta16_l1": (
                        float(delta16[i]) if float(motion16_counts[i]) > 0.0 else None
                    ),
                    "active16_l1": (
                        float(active16[i]) if float(active16_counts[i]) > 0.0 else None
                    ),
                    "motion16_mean": (
                        float(motion16_mean[i]) if float(motion16_counts[i]) > 0.0 else None
                    ),
                    "active16_fraction": (
                        float(active16_fraction[i]) if float(motion16_counts[i]) > 0.0 else None
                    ),
                    "active16_any": int(float(active16_counts[i]) > 0.0),
                    "events": frame_events,
                }
                for k in PREFIXES:
                    record[f"prefix_{k}_l1"] = prefix_values[str(k)]["l1"][i]
                    record[f"prefix_{k}_raw"] = prefix_values[str(k)]["raw"][i]
                records.append(record)
            cursor += batch_size_actual
            batches += 1
            if cursor >= len(dataset):
                break
    if cursor != len(records):
        raise RuntimeError("Internal frame/episode alignment failure")

    scalar_keys = [
        "l1", "raw", "arm_left", "arm_right", "gripper",
        "arm_left16", "arm_right16", "gripper16", "raw16",
        "delta16_l1", "active16_l1", "motion16_mean", "active16_fraction", "active16_any",
    ]
    for k in PREFIXES:
        scalar_keys.extend([f"prefix_{k}_l1", f"prefix_{k}_raw"])

    summary: dict[str, Any] = {
        "task": task,
        "frames": len(records),
        "episodes": len({record["episode"] for record in records}),
        "batches": batches,
        "metrics": {},
        "gripper_events": {
            "left": _event_f1(event_totals["left"]),
            "right": _event_f1(event_totals["right"]),
            "overall": _event_f1(
                {
                    key: event_totals["left"][key] + event_totals["right"][key]
                    for key in ("tp", "fp", "fn", "timing_abs", "matched")
                }
            ),
        },
    }
    for key in scalar_keys:
        summary["metrics"][key] = _group_means(records, key)
    # Keep per-task group means but drop the long per-episode map from the summary
    # except for a compact aggregate; episode-level data can be recomputed if needed.
    compact: dict[str, Any] = {"task": task, "frames": len(records), "episodes": summary["episodes"]}
    compact["metrics"] = {
        key: {
            "frame_weighted": value["frame_weighted"],
            "task_equal": value["task_equal"],
            "episode_equal": value["episode_equal"],
        }
        for key, value in summary["metrics"].items()
    }
    compact["gripper_events"] = summary["gripper_events"]
    # Per-episode aggregates for paired bootstrap / multi-seed reporting.
    by_episode: dict[str, Any] = {}
    episode_ids_local = sorted({int(record["episode"]) for record in records})
    for episode_id in episode_ids_local:
        episode_records = [
            record for record in records if int(record["episode"]) == episode_id
        ]
        exec_values = [
            float(record["prefix_16_l1"])
            for record in episode_records
            if record.get("prefix_16_l1") is not None
        ]
        full_values = [float(record["l1"]) for record in episode_records]
        event_counts = {
            name: {"tp": 0.0, "fp": 0.0, "fn": 0.0, "matched": 0.0, "timing_abs": 0.0}
            for name in ("left", "right")
        }
        for record in episode_records:
            for name in ("left", "right"):
                for key in ("tp", "fp", "fn", "matched", "timing_abs"):
                    event_counts[name][key] += float(
                        (record.get("events") or {}).get(name, {}).get(key, 0.0) or 0.0
                    )
        by_episode[str(episode_id)] = {
            "episode": episode_id,
            "frames": len(episode_records),
            "exec16_l1": _mean(exec_values),
            "l1": _mean(full_values),
            "events": event_counts,
        }
    compact["by_episode"] = by_episode
    return compact


def evaluate_variant(
    variant: str,
    checkpoint: Path,
    *,
    splits: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_batches: int = 0,
) -> dict[str, Any]:
    policy, payload = load_v2_checkpoint(checkpoint, device=device)
    base_config = OmegaConf.create(payload["config"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    result: dict[str, Any] = {
        "variant": variant,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "splits": {},
    }
    for split in splits:
        split_config = evaluation_config(base_config, split)
        tasks = list(split_config.evaluation[split].tasks)
        by_task: dict[str, Any] = {}
        for task in tasks:
            task_config = OmegaConf.create(OmegaConf.to_container(split_config, resolve=True))
            OmegaConf.update(task_config, "dataset.include_tasks", [task], merge=False)
            by_task[task] = evaluate_task(
                policy,
                task_config,
                task,
                device,
                batch_size=batch_size,
                num_workers=num_workers,
                use_bf16=use_bf16,
                max_batches=max_batches,
            )
            print(f"[detailed] {variant} {split} {task} done", flush=True)
        result["splits"][split] = {"tasks": tasks, "by_task": by_task}
    return result


def _combined_scalar(by_task: dict[str, Any], path: list[str]) -> dict[str, Any]:
    per_task: dict[str, float | None] = {}
    for task, data in by_task.items():
        value: Any = data
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        per_task[task] = value
    valid = [value for value in per_task.values() if value is not None]
    return {"task_equal": _mean(valid), "by_task": per_task}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_v2", "no_jepa", "no_next_action", "no_language", "frozen_backbones"],
    )
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument(
        "--checkpoint_epoch",
        type=int,
        default=None,
        help=(
            "Evaluate checkpoint_epoch_{N}.pt instead of best.pt (for same-epoch "
            "decoupling controls). Results are written as {variant}__ep{N}.json."
        ),
    )
    parser.add_argument(
        "--output_dir", default="experiments/robotwin_v2/results/mini_ablations/v21/detailed"
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    all_results: dict[str, Any] = {"variants": {}}
    for variant in args.variants:
        if args.checkpoint_epoch is None:
            checkpoint = Path(args.save_dir) / variant / "best.pt"
            result_name = variant
        else:
            checkpoint = (
                Path(args.save_dir) / variant / f"checkpoint_epoch_{args.checkpoint_epoch}.pt"
            )
            result_name = f"{variant}__ep{args.checkpoint_epoch}"
        print(f"[detailed] loading {variant} from {checkpoint}", flush=True)
        result = evaluate_variant(
            variant,
            checkpoint,
            splits=tuple(args.splits),
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.max_batches,
        )
        all_results["variants"][result_name] = result
        (output_dir / f"{result_name}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    (output_dir / "all_variants.json").write_text(
        json.dumps(all_results, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {output_dir / 'all_variants.json'}", flush=True)


if __name__ == "__main__":
    main()
