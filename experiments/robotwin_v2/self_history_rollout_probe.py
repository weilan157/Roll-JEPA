"""Offline self-history block rollout probe for Roll-JEPA V2.1 P1.5.

Quantifies history error accumulation without a simulator: for every episode the
model is rolled out in blocks of 16 executed actions.  In ``self_history`` mode
each block is conditioned on the model's own 16th predicted command from the
previous block; in ``teacher_history`` mode it is conditioned on the expert's
last executed command from the cache.  The first block uses the cache's initial
history in both modes (causal raw: a_0 valid; legacy retained: masked).  Overlap
between blocks is unavoidable for a chunked policy: only the 16
executed steps of each block contribute to the metrics, matching Exec16.

This is an offline probe on demonstration observations, not closed-loop success.
For legacy retained-frame caches a block of 16 retained frames is an
approximation of 16 raw control steps; for causal raw caches (action_shift=1) it
is exactly 16 raw steps.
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
from .detailed_eval import _event_counts
from .metrics import evaluation_config
from .train_v2 import prepare_batch

EXEC = 16
CHUNK = 32
GRIPPER = [6, 13]
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
MODES = ("teacher_history", "self_history")


def _step_weighted_l1(pred_norm: torch.Tensor, target_raw: torch.Tensor, policy: Any) -> torch.Tensor:
    target_norm = policy.normalize_action(target_raw).float()
    errors = (pred_norm.float() - target_norm).abs()
    weights = torch.ones(14, device=errors.device, dtype=torch.float32)
    weights[GRIPPER] = float(policy.gripper_loss_weight)
    return (errors * weights).sum(dim=-1) / weights.sum()


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"blocks": 0}
    def mean(key: str) -> float | None:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return float(np.mean(values)) if values else None

    by_block: dict[str, list[dict[str, Any]]] = {}
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_block.setdefault(str(row["block"]), []).append(row)
        by_task.setdefault(str(row["task"]), []).append(row)
    block_summary = {}
    for block in sorted(by_block, key=int):
        items = by_block[block]
        block_summary[block] = {
            "windows": len(items),
            "exec16_l1": mean_from(items, "exec16_l1"),
            "first_step_l1": mean_from(items, "first_step_l1"),
            "full32_l1": mean_from(items, "full32_l1"),
            "arm_mae_16": mean_from(items, "arm_mae_16"),
            "gripper_mae_16": mean_from(items, "gripper_mae_16"),
        }
    return {
        "blocks": len(rows),
        "episodes": len({row["episode_key"] for row in rows}),
        "exec16_l1": mean("exec16_l1"),
        "first_step_l1": mean("first_step_l1"),
        "full32_l1": mean("full32_l1"),
        "arm_mae_16": mean("arm_mae_16"),
        "gripper_mae_16": mean("gripper_mae_16"),
        "by_block": block_summary,
        "by_task": {
            task: {
                "blocks": len(items),
                "exec16_l1": mean_from(items, "exec16_l1"),
                "first_step_l1": mean_from(items, "first_step_l1"),
                "full32_l1": mean_from(items, "full32_l1"),
            }
            for task, items in sorted(by_task.items())
        },
    }


def mean_from(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _episode_groups(dataset: Any) -> list[dict[str, Any]]:
    """Group dataset indices into episodes and assign local retained t."""
    base = dataset.base_dataset
    ends = np.asarray(base.ends, dtype=np.int64)
    indices = (
        np.asarray(dataset.indices, dtype=np.int64)
        if getattr(dataset, "indices", None) is not None
        else np.arange(len(base), dtype=np.int64)
    )
    episode_ids = np.searchsorted(ends, indices, side="right")
    task_names = list(base.task_names)
    groups: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for ds_index, base_index, episode_id in zip(
        range(len(indices)), indices, episode_ids
    ):
        if current is None or current["episode_id"] != int(episode_id):
            episode = base.episodes[int(episode_id)]
            length = int(episode[2])
            start = int(ends[int(episode_id)]) - length
            current = {
                "episode_id": int(episode_id),
                "task": str(task_names[int(episode[1])]),
                "episode_key": f"{task_names[int(episode[1])]}/{int(episode_id)}",
                "length": length,
                "start": start,
                "ds_indices": [],
            }
            groups.append(current)
        current["ds_indices"].append(int(ds_index))
        local_t = int(base_index) - int(current["start"])
        if local_t != len(current["ds_indices"]) - 1:
            raise RuntimeError("dataset indices are not contiguous within an episode")
    return groups


def _evaluate_block(
    policy: Any,
    backbone: Any | None,
    config: Any,
    samples: list[dict[str, Any]],
    device: torch.device,
    use_bf16: bool,
    mode: str,
    block: int,
) -> list[dict[str, Any]]:
    from .train_v2 import prepare_batch

    if not samples:
        return []
    batch = v2_collate_fn(samples)
    inputs = prepare_batch(batch, policy, config, device)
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
    with torch.inference_mode():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            output = policy.predict(**{k: inputs[k] for k in predict_keys if k in inputs})
    pred_norm = output["action"].detach().float()
    pred_raw = policy.denormalize_action(pred_norm).detach().float()
    target_raw = inputs["action_sequence"].detach().float()
    mask = inputs["action_mask"].detach().bool()
    step_l1 = _step_weighted_l1(pred_norm, target_raw, policy)
    errors_raw = (pred_raw - target_raw).abs()
    mask_f = mask.float()
    counts = mask_f.sum(dim=1).clamp_min(1.0)
    step_idx = torch.arange(CHUNK, device=mask.device).unsqueeze(0)
    mask16 = mask & (step_idx < EXEC)
    counts16 = mask16.float().sum(dim=1).clamp_min(1.0)

    def raw_group(dims: list[int], active: torch.Tensor) -> torch.Tensor:
        active_f = active.float().unsqueeze(-1)
        return (errors_raw[..., dims] * active_f).sum(dim=(1, 2)) / (
            counts16 * len(dims)
        )

    arm_mae = raw_group(ARM, mask16)
    grip_mae = raw_group(GRIPPER, mask16)
    rows: list[dict[str, Any]] = []
    for i, sample in enumerate(samples):
        exec16 = float((step_l1[i] * mask16[i].float()).sum() / counts16[i])
        first = float(step_l1[i, 0]) if bool(mask16[i, 0]) else None
        full32 = float((step_l1[i] * mask_f[i]).sum() / counts[i])
        valid_steps = int(mask16[i].sum())
        previous = None
        if block == 0 and bool(sample.get("previous_action_mask", torch.tensor(False))):
            previous = sample["previous_action"].detach().float().cpu().numpy()
        rows.append(
            {
                "block": block,
                "task": sample["_task"],
                "episode_key": sample["_episode_key"],
                "episode_id": int(sample["_episode_id"]),
                "t": int(sample["_t"]),
                "episode_length": int(sample["_length"]),
                "exec16_l1": exec16,
                "first_step_l1": first,
                "full32_l1": full32,
                "arm_mae_16": float(arm_mae[i]),
                "gripper_mae_16": float(grip_mae[i]),
                "pred_raw": pred_raw[i].detach().cpu().numpy(),
                "exec_pred": pred_raw[i, :valid_steps].detach().cpu().numpy()
                if valid_steps > 0
                else np.zeros((0, 14), dtype=np.float32),
                "exec_target": target_raw[i, :valid_steps].detach().float().cpu().numpy()
                if valid_steps > 0
                else np.zeros((0, 14), dtype=np.float32),
                "valid_steps": valid_steps,
                "initial_prev": previous,
            }
        )
    return rows


def _event_f1(counts: dict[str, float]) -> dict[str, Any]:
    tp, fp, fn = float(counts["tp"]), float(counts["fp"]), float(counts["fn"])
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
        "matched_events": int(counts.get("matched", 0)),
        "mean_abs_timing_error": (
            float(counts.get("timing_abs", 0.0)) / float(counts["matched"])
            if counts.get("matched", 0) > 0
            else None
        ),
    }


def _stitched_event_metrics(
    episode_preds: dict[int, list[np.ndarray]],
    episode_targets: dict[int, list[np.ndarray]],
    episode_prev: dict[int, np.ndarray | None],
    episode_tasks: dict[int, str],
) -> dict[str, Any]:
    """Full-episode event F1 after stitching predicted 16-step execution blocks."""
    totals = {
        "left": {"tp": 0.0, "fp": 0.0, "fn": 0.0, "timing_abs": 0.0, "matched": 0.0},
        "right": {"tp": 0.0, "fp": 0.0, "fn": 0.0, "timing_abs": 0.0, "matched": 0.0},
    }
    by_task: dict[str, dict[str, dict[str, float]]] = {}
    episode_f1: dict[str, list[float]] = {"left": [], "right": []}
    episodes_with_events = 0
    episodes_with_predictions = 0
    total_steps = 0
    for episode_id in sorted(episode_preds):
        pred = np.concatenate(episode_preds[episode_id], axis=0)
        target = np.concatenate(episode_targets[episode_id], axis=0)
        if len(pred) == 0:
            continue
        previous = episode_prev.get(episode_id)
        if previous is not None:
            pred = np.concatenate([previous[None], pred], axis=0)
            target = np.concatenate([previous[None], target], axis=0)
        task = episode_tasks.get(episode_id, "unknown")
        mask = np.ones(len(pred), dtype=bool)
        total_steps += len(pred)
        episode_has_target = False
        episode_has_pred = False
        for gripper_index, name in enumerate(("left", "right")):
            target_open = target[:, GRIPPER[gripper_index]] >= 0.5
            pred_open = pred[:, GRIPPER[gripper_index]] >= 0.5
            counts = _event_counts(target_open, pred_open, mask, tolerance=1)
            for key in ("tp", "fp", "fn", "matched"):
                totals[name][key] += counts[key]
            totals[name]["timing_abs"] += counts["timing_abs"]
            task_counts = by_task.setdefault(task, {}).setdefault(
                name, {"tp": 0.0, "fp": 0.0, "fn": 0.0, "timing_abs": 0.0, "matched": 0.0}
            )
            for key in ("tp", "fp", "fn", "matched"):
                task_counts[key] += counts[key]
            task_counts["timing_abs"] += counts["timing_abs"]
            if counts["tp"] + counts["fn"] > 0:
                episode_has_target = True
            if counts["tp"] + counts["fp"] > 0:
                episode_has_pred = True
            f1 = _event_f1(counts)["f1"]
            if f1 is not None:
                episode_f1[name].append(float(f1))
        episodes_with_events += int(episode_has_target)
        episodes_with_predictions += int(episode_has_pred)
    overall_totals = {
        key: totals["left"][key] + totals["right"][key]
        for key in ("tp", "fp", "fn", "timing_abs", "matched")
    }
    return {
        "episodes": len(episode_preds),
        "episodes_with_target_events": episodes_with_events,
        "episodes_with_predicted_events": episodes_with_predictions,
        "stitched_steps": total_steps,
        "left": _event_f1(totals["left"]),
        "right": _event_f1(totals["right"]),
        "overall": _event_f1(overall_totals),
        "episode_macro_f1": {
            "left": float(np.mean(episode_f1["left"])) if episode_f1["left"] else None,
            "right": float(np.mean(episode_f1["right"])) if episode_f1["right"] else None,
        },
        "by_task": {
            task: {
                name: _event_f1(counts) for name, counts in names.items()
            }
            for task, names in sorted(by_task.items())
        },
        "note": (
            "Executed predictions are stitched in block order (first 16 steps per block, "
            "non-overlapping) into one full-episode command sequence; transitions use the "
            "same threshold 0.5 and +/-1-step greedy matching as detailed_eval. For causal "
            "protocols the t=0 active command a_0 is prepended as the initial state."
        ),
    }


def rollout_variant(
    variant: str,
    checkpoint: Path,
    *,
    splits: tuple[str, ...],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_blocks: int = 0,
) -> dict[str, Any]:
    policy, payload = load_v2_checkpoint(checkpoint, device=device)
    policy.eval()
    base_config = OmegaConf.create(payload["config"])
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    result: dict[str, Any] = {
        "variant": variant,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "protocol": {
            "block_actions": EXEC,
            "chunk": int(policy.action_chunk_size),
            "action_representation": getattr(policy, "action_representation", "absolute"),
            "action_shift": int(base_config.dataset.get("action_shift", 0)),
            "uses_action_history": bool(policy.uses_action_history),
            "note": (
                "Offline block rollout on demonstration observations; self-history uses "
                "the model's 16th executed prediction of the previous block. Not closed-loop."
            ),
        },
        "splits": {},
    }
    if not policy.uses_action_history:
        result["error"] = "checkpoint does not use action history"
        return result
    for split in splits:
        split_config = evaluation_config(base_config, split)
        tasks = list(split_config.evaluation[split].tasks)
        dataset = make_v2_dataset(split_config)
        groups = _episode_groups(dataset)
        max_len = max(group["length"] for group in groups)
        n_blocks = (max_len + EXEC - 1) // EXEC
        if max_blocks > 0:
            n_blocks = min(n_blocks, max_blocks)
        print(
            f"[rollout] {variant} {split}: {len(groups)} episodes, {n_blocks} blocks",
            flush=True,
        )
        split_result: dict[str, Any] = {
            "tasks": tasks,
            "episodes": len(groups),
            "max_blocks": n_blocks,
            "modes": {},
        }
        for mode in MODES:
            self_previous: dict[int, np.ndarray] = {}
            rows: list[dict[str, Any]] = []
            episode_preds: dict[int, list[np.ndarray]] = {}
            episode_targets: dict[int, list[np.ndarray]] = {}
            episode_prev: dict[int, np.ndarray | None] = {}
            episode_tasks = {group["episode_id"]: group["task"] for group in groups}
            for block in range(n_blocks):
                samples: list[dict[str, Any]] = []
                for group in groups:
                    local_t = block * EXEC
                    if local_t >= group["length"]:
                        continue
                    ds_index = group["ds_indices"][local_t]
                    sample = dict(dataset[ds_index])
                    sample["_task"] = group["task"]
                    sample["_episode_key"] = group["episode_key"]
                    sample["_episode_id"] = group["episode_id"]
                    sample["_t"] = local_t
                    sample["_length"] = group["length"]
                    if mode == "self_history" and block > 0:
                        sample["previous_action"] = torch.from_numpy(
                            np.asarray(self_previous[group["episode_id"]], dtype=np.float32)
                        )
                        sample["previous_action_mask"] = torch.tensor(True)
                    samples.append(sample)
                for start in range(0, len(samples), batch_size):
                    chunk = samples[start : start + batch_size]
                    rows.extend(
                        _evaluate_block(
                            policy, None, split_config, chunk, device, use_bf16, mode, block
                        )
                    )
                for row in rows:
                    if row["block"] != block:
                        continue
                    if row["valid_steps"] > 0:
                        episode_preds.setdefault(row["episode_id"], []).append(row["exec_pred"])
                        episode_targets.setdefault(row["episode_id"], []).append(
                            row["exec_target"]
                        )
                        if row.get("initial_prev") is not None:
                            episode_prev[row["episode_id"]] = row["initial_prev"]
                    if mode == "self_history":
                        self_previous[row["episode_id"]] = row["pred_raw"][EXEC - 1]
                print(
                    f"[rollout] {variant} {split} {mode} block={block} samples={len(samples)}",
                    flush=True,
                )
            drop_keys = ("pred_raw", "exec_pred", "exec_target", "initial_prev")
            cleaned = [{k: v for k, v in row.items() if k not in drop_keys} for row in rows]
            mode_summary = _summarize(cleaned)
            mode_summary["event_f1_stitched"] = _stitched_event_metrics(
                episode_preds, episode_targets, episode_prev, episode_tasks
            )
            split_result["modes"][mode] = mode_summary
        # First-block equality is a sanity check that both modes start identically.
        teacher_first = split_result["modes"]["teacher_history"]["by_block"].get("0", {})
        self_first = split_result["modes"]["self_history"]["by_block"].get("0", {})
        split_result["first_block_equal"] = bool(
            abs(
                float(teacher_first.get("exec16_l1") or 0.0)
                - float(self_first.get("exec16_l1") or 0.0)
            )
            < 1e-6
        )
        result["splits"][split] = split_result
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_v2_prev_action", "full_v2_prev_action_no_language"],
    )
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_blocks", type=int, default=0)
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v21/p15/self_history_rollout.json",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    payload: dict[str, Any] = {"variants": {}, "protocol": "P1.5 self-history block rollout"}
    for variant in args.variants:
        checkpoint = Path(args.save_dir) / variant / "best.pt"
        if not checkpoint.exists():
            print(f"[rollout] skip {variant}: {checkpoint} missing", flush=True)
            continue
        payload["variants"][variant] = rollout_variant(
            variant,
            checkpoint,
            splits=tuple(args.splits),
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_blocks=args.max_blocks,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
