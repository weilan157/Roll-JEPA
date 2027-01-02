"""Causal probe for V2.1 P1 A1 previous-action history.

For checkpoints trained with ``model.action_history.enabled=true``, evaluate the
current-action head under three history conditions on held-out demonstrations:

- ``teacher_forced``: the real previous expert command a_{t-1};
- ``no_history``: zero action with the no-history flag at every frame;
- ``mismatched_history``: a real previous command taken from a frame half the
  task dataset away (a different episode/trajectory phase), same mask.

This is an offline teacher-forced diagnostic, not a closed-loop or deployment
history measurement.  At inference V2Inference feeds its own last executed
command, so the deployment distribution can differ from the expert history.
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
from .metrics import (
    _accumulate_action,
    _batch_action_stats,
    _finalize_action,
    _new_action_acc,
    evaluation_config,
)
from .train_v2 import prepare_batch

CONDITIONS = ("teacher_forced", "no_history", "mismatched_history")
MODES = ("full", "exec16")
ACTION_DIM = 14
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


def _new_accs() -> dict[str, dict[str, dict[str, Any]]]:
    return {
        condition: {mode: _new_action_acc() for mode in MODES}
        for condition in CONDITIONS
    }


def _mismatched_history(dataset: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return far-away real previous commands for each local dataset index.

    For valid frames the raw previous action comes from a frame half the task
    dataset away, so it is a physically plausible action from another episode
    or trajectory phase. Episode-start rows keep their original no-history mask.
    """
    base = getattr(dataset, "base_dataset", None)
    if base is None or not all(
        hasattr(base, name) for name in ("vectors", "ends", "episodes", "chunk")
    ):
        return None
    count = len(dataset)
    mapping = getattr(dataset, "indices", None)
    own = torch.zeros(count, ACTION_DIM)
    valid = torch.zeros(count, dtype=torch.bool)
    for local in range(count):
        base_index = int(mapping[local]) if mapping is not None else local
        episode = int(base.ends.searchsorted(base_index, side="right"))
        length = int(base.episodes[episode][2])
        start = int(base.ends[episode]) - length
        t = int(base_index) - start
        if t > 0:
            source = start + t - 1
            own[local] = torch.from_numpy(
                np.array(base.vectors[source, :14], dtype=np.float32)
            )
            valid[local] = True
    shift = max(1, count // 2)
    mismatched = torch.zeros_like(own)
    for local in range(count):
        if not valid[local]:
            continue
        candidate = (local + shift) % count
        for _ in range(count):
            if valid[candidate]:
                mismatched[local] = own[candidate]
                break
            candidate = (candidate + 1) % count
    # Rows without valid history keep zeros. Their caller-provided mask is also
    # false, so the encoder ignores the action and sees the no-history flag.
    return mismatched, valid


def _condition_inputs(
    base: dict[str, Any],
    condition: str,
    mismatched_action: torch.Tensor | None,
) -> dict[str, Any]:
    inputs = dict(base)
    previous = base["previous_action"]
    mask = base["previous_action_mask"]
    if condition == "teacher_forced":
        pass
    elif condition == "no_history":
        inputs["previous_action"] = torch.zeros_like(previous)
        inputs["previous_action_mask"] = torch.zeros_like(mask)
    elif condition == "mismatched_history":
        if mismatched_action is None:
            raise RuntimeError("Mismatched history requires a RoboTwin cache dataset")
        # Keep the original validity flags; valid rows receive a real command
        # from a far-away frame, episode-start rows stay masked.
        inputs["previous_action"] = mismatched_action
    else:
        raise ValueError(f"Unknown history condition: {condition}")
    return inputs


def _predict_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in ("previous_action", "previous_action_mask") if key not in inputs]
    if missing:
        raise ValueError(
            "Checkpoint did not expose action history inputs: " + ", ".join(missing)
        )
    return {key: inputs[key] for key in _PREDICTION_KEYS if key in inputs}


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
        raise ValueError(
            f"{variant} was not trained with action_history; run this probe on A1 variants only"
        )
    base_config = payload.get("config")
    if base_config is None:
        raise ValueError("Checkpoint has no config")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    report: dict[str, Any] = {
        "variant": variant,
        "checkpoint": str(checkpoint.resolve()),
        "conditions": list(CONDITIONS),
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
            mismatched = _mismatched_history(dataset)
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
            cursor = 0
            for batch_index, batch in enumerate(loader):
                if max_batches > 0 and batch_index >= max_batches:
                    break
                inputs = prepare_batch(batch, policy, task_config, device)
                prediction_inputs = _predict_inputs(inputs)
                target = inputs["action_sequence"]
                mask = inputs["action_mask"]
                batch_rows = target.shape[0]
                mismatch_action = (
                    mismatched[0][cursor : cursor + batch_rows].to(device)
                    if mismatched is not None
                    else None
                )
                cursor += batch_rows
                for condition in CONDITIONS:
                    conditional = _condition_inputs(
                        prediction_inputs, condition, mismatch_action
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
                f"[history-probe] {variant} {split} {task} "
                f"teacher={finalized['teacher_forced']['full']['action_normalized_weighted_l1']:.5f} "
                f"no_history={finalized['no_history']['full']['action_normalized_weighted_l1']:.5f} "
                f"mismatched={finalized['mismatched_history']['full']['action_normalized_weighted_l1']:.5f}",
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
    parser.add_argument(
        "--save_dir", default="checkpoints/robotwin_v2/mini_ablations"
    )
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v21/p1/action_history_probe.json",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    payload: dict[str, Any] = {
        "scope": (
            "Offline teacher-forced current-action probe; not closed-loop success "
            "and not a deployment-history measurement."
        ),
        "variants": {},
    }
    for variant in args.variants:
        checkpoint = Path(args.save_dir) / variant / "best.pt"
        print(f"[history-probe] loading {variant} from {checkpoint}", flush=True)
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
