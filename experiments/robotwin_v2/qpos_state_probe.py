"""Causal probe for V2.1 P1 A2 measured-qpos state input.

Evaluates A2 checkpoints (30-D state) under three qpos conditions while keeping
images, endpose/gripper command, semantics and action history unchanged:

- ``correct``: the measured qpos from the aligned qpos cache;
- ``mean_qpos``: the train-split centre (normalized 0) in all qpos slots;
- ``shuffled_qpos``: qpos slots taken from another row in the same batch
  (endpose/gripper command remains the current row's, so they are inconsistent).

Offline teacher-forced diagnostic only; not closed-loop and not deployment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .checkpoint import load_v2_checkpoint
from .data import make_v2_dataset, v2_collate_fn
from .metrics import (
    _accumulate_action,
    _batch_action_stats,
    _finalize_action,
    _new_action_acc,
    evaluation_config,
)
from .train_v2 import prepare_batch

CONDITIONS = ("correct", "mean_qpos", "shuffled_qpos")
MODES = ("full", "exec16")
_PREDICTION_KEYS = (
    "pixel_values",
    "state",
    "role_input_ids",
    "role_attention_mask",
    "field_ids",
    "pixel_attention_mask",
    "spatial_shapes",
    "previous_action",
    "previous_action_mask",
    "current_qpos",
)
QPOS_LEFT = slice(8, 15)
QPOS_RIGHT = slice(23, 30)


def _new_accs() -> dict[str, dict[str, dict[str, Any]]]:
    return {
        condition: {mode: _new_action_acc() for mode in MODES}
        for condition in CONDITIONS
    }


def _condition_inputs(
    base: dict[str, Any],
    condition: str,
    center: torch.Tensor,
) -> dict[str, Any]:
    inputs = dict(base)
    state = base["state"].clone()
    batch = state.shape[0]
    if condition == "correct":
        pass
    elif condition == "mean_qpos":
        state[:, QPOS_LEFT] = center[QPOS_LEFT]
        state[:, QPOS_RIGHT] = center[QPOS_RIGHT]
    elif condition == "shuffled_qpos":
        if batch > 1:
            order = torch.roll(
                torch.arange(batch, device=state.device), shifts=max(1, batch // 2)
            )
            state[:, QPOS_LEFT] = state[order][:, QPOS_LEFT]
            state[:, QPOS_RIGHT] = state[order][:, QPOS_RIGHT]
    else:
        raise ValueError(f"Unknown qpos condition: {condition}")
    inputs["state"] = state
    return inputs


@torch.inference_mode()
def probe_variant(
    variant: str,
    checkpoint: Path,
    *,
    splits: list[str],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_batches: int,
) -> dict[str, Any]:
    policy, payload = load_v2_checkpoint(checkpoint, device=device)
    if not policy.uses_action_history:
        raise ValueError(f"{variant} has no action history; expected A2 variant")
    if policy.state_encoder.per_arm_dim != 15:
        raise ValueError(
            f"{variant} does not use 30-D qpos state (per_arm_dim="
            f"{policy.state_encoder.per_arm_dim})"
        )
    base_config = payload.get("config")
    if base_config is None:
        raise ValueError("Checkpoint has no config")
    # Train-split centre: raw value mapping to normalized zero for each qpos slot.
    center = 0.5 * (policy.state_min + policy.state_max)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    report: dict[str, Any] = {
        "variant": variant,
        "checkpoint": str(checkpoint.resolve()),
        "conditions": list(CONDITIONS),
        "qpos_slots": {"left": [8, 15], "right": [23, 30]},
        "splits": {},
    }
    for split in splits:
        split_config = evaluation_config(base_config, split)
        spec = (split_config.get("evaluation", {}) or {}).get(split, {}) or {}
        tasks = list(spec.get("tasks") or split_config.dataset.get("include_tasks") or [])
        if not tasks:
            raise ValueError(f"No tasks configured for split {split}")
        task_results: dict[str, Any] = {}
        task_equal: dict[str, dict[str, list[float]]] = {
            condition: {mode: {"l1": [], "raw": []} for mode in MODES}
            for condition in CONDITIONS
        }
        global_acc = _new_accs()
        for task in tasks:
            task_config = OmegaConf.create(
                OmegaConf.to_container(split_config, resolve=True)
            )
            OmegaConf.update(task_config, "dataset.include_tasks", [task], merge=False)
            dataset = make_v2_dataset(task_config)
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
            task_acc = _new_accs()
            for batch_index, batch in enumerate(loader):
                if max_batches > 0 and batch_index >= max_batches:
                    break
                inputs = prepare_batch(batch, policy, task_config, device)
                if inputs["state"].shape[1] != 30:
                    raise ValueError(
                        f"Expected 30-D state, got {tuple(inputs['state'].shape)}"
                    )
                prediction_inputs = {
                    key: inputs[key] for key in _PREDICTION_KEYS if key in inputs
                }
                target = inputs["action_sequence"]
                mask = inputs["action_mask"]
                for condition in CONDITIONS:
                    conditional = _condition_inputs(
                        prediction_inputs, condition, center.to(device)
                    )
                    with torch.amp.autocast(
                        "cuda", dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        output = policy.predict(**conditional)
                    prediction = output["action"]
                    for mode, step_slice in (("full", slice(None)), ("exec16", slice(0, 16))):
                        stats = _batch_action_stats(
                            prediction[:, step_slice],
                            target[:, step_slice],
                            mask[:, step_slice],
                            policy,
                            policy.gripper_loss_weight,
                        )
                        _accumulate_action(task_acc[condition][mode], stats)
                        _accumulate_action(global_acc[condition][mode], stats)
            finalized: dict[str, Any] = {}
            for condition in CONDITIONS:
                finalized[condition] = {}
                for mode in MODES:
                    metrics = _finalize_action(
                        task_acc[condition][mode], include_by_step=False
                    )
                    finalized[condition][mode] = metrics
                    task_equal[condition][mode]["l1"].append(
                        metrics["action_normalized_weighted_l1"]
                    )
                    task_equal[condition][mode]["raw"].append(metrics["action_raw_mae"])
            task_results[task] = finalized
            print(
                f"[qpos-probe] {variant} {split} {task} "
                f"correct={finalized['correct']['full']['action_normalized_weighted_l1']:.5f} "
                f"mean={finalized['mean_qpos']['full']['action_normalized_weighted_l1']:.5f} "
                f"shuffled={finalized['shuffled_qpos']['full']['action_normalized_weighted_l1']:.5f}",
                flush=True,
            )
        overall: dict[str, Any] = {}
        for condition in CONDITIONS:
            overall[condition] = {
                "frame_weighted": {
                    mode: _finalize_action(global_acc[condition][mode], include_by_step=False)
                    for mode in MODES
                },
                "task_equal": {
                    mode: {
                        "action_normalized_weighted_l1": sum(
                            task_equal[condition][mode]["l1"]
                        )
                        / len(tasks),
                        "action_raw_mae": sum(task_equal[condition][mode]["raw"])
                        / len(tasks),
                    }
                    for mode in MODES
                },
            }
        report["splits"][split] = {
            "tasks": tasks,
            "by_task": task_results,
            "overall": overall,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", required=True)
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v21/p1/qpos/qpos_state_probe.json",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    payload: dict[str, Any] = {
        "scope": (
            "Offline teacher-forced current-action probe for A2 qpos state input; "
            "not closed-loop success."
        ),
        "variants": {},
    }
    for variant in args.variants:
        checkpoint = Path(args.save_dir) / variant / "best.pt"
        print(f"[qpos-probe] loading {variant} from {checkpoint}", flush=True)
        payload["variants"][variant] = probe_variant(
            variant,
            checkpoint,
            splits=list(args.splits),
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.max_batches,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
