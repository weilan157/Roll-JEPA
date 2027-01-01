"""Language sensitivity probe for Roll-JEPA V2 checkpoints (V2.1 P0).

For the held-out ``turn_switch`` validation task, run the same images/state under
four semantic conditions:

- ``correct``: the actual validation plan (press switch; arm both);
- ``empty``: "none" phrases and zero structured field IDs;
- ``shuffled_object``: the seen training plan for click_bell (press bell);
- ``counterfactual_skill``: a synthetic pick-switch plan (same object, different skill).

It reports target-action errors, prediction changes relative to ``correct``,
semantic-token changes, fusion attention changes, and whether the scene token
remains task-independent.  No retraining is performed.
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
from .policy import plan_semantic_inputs
from .schema import TaskPlan, load_plan_table
from .text import (
    build_role_phrases,
    collate_field_ids,
    field_ids_for_step,
    tokenize_role_phrases,
)
from .train_v2 import prepare_batch

CONDITIONS = ("correct", "empty", "shuffled_object", "counterfactual_skill")


def _build_conditions(train_plans_path: Path) -> dict[str, TaskPlan | None]:
    train_plans = load_plan_table(train_plans_path)
    click_bell = train_plans["click_bell"]
    pick_switch = TaskPlan.from_dict(
        {
            "goal": "pick up the switch",
            "steps": [
                {
                    "skill": "pick",
                    "arm": "both",
                    "source": "switch",
                    "gripper": "close",
                }
            ],
        }
    )
    return {
        "correct": None,
        "empty": "empty",  # type: ignore[dict-item]
        "shuffled_object": click_bell,
        "counterfactual_skill": pick_switch,
    }


def _empty_semantic_inputs(
    batch_size: int, tokenizer: Any, max_length: int, device: torch.device
) -> dict[str, Any]:
    phrases = [
        {
            "source": "source object: none",
            "target": "target: none",
            "task": "goal: none",
        }
        for _ in range(batch_size)
    ]
    fields = [
        {
            "skill": 0,
            "arm": 0,
            "relation": 0,
            "direction": 0,
            "from_arm": 0,
            "to_arm": 0,
        }
        for _ in range(batch_size)
    ]
    tokenized = tokenize_role_phrases(tokenizer, phrases, max_length=max_length)
    field_tensors = collate_field_ids(fields, device=device)
    return {
        "role_input_ids": tokenized["input_ids"].to(device),
        "role_attention_mask": tokenized["attention_mask"].to(device),
        "field_ids": field_tensors,
    }


def _plan_semantic_inputs(
    plan: TaskPlan, batch_size: int, tokenizer: Any, max_length: int, device: torch.device
) -> dict[str, Any]:
    phrases = build_role_phrases(plan, 0)
    tokenized = tokenize_role_phrases(tokenizer, [phrases] * batch_size, max_length=max_length)
    field_ids = [field_ids_for_step(plan.task_at(0)) for _ in range(batch_size)]
    return {
        "role_input_ids": tokenized["input_ids"].to(device),
        "role_attention_mask": tokenized["attention_mask"].to(device),
        "field_ids": collate_field_ids(field_ids, device=device),
    }


def _correct_semantic_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "role_input_ids": inputs["role_input_ids"],
        "role_attention_mask": inputs["role_attention_mask"],
        "field_ids": inputs["field_ids"],
    }


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float().reshape(a.shape[0], -1)
    b = b.float().reshape(b.shape[0], -1)
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item())


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def probe_variant(
    variant: str,
    checkpoint: Path,
    *,
    train_plans_path: Path,
    split: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_batches: int,
    probe_batches: int,
    attention_dir: Path,
) -> dict[str, Any]:
    policy, payload = load_v2_checkpoint(checkpoint, device=device)
    base_config = OmegaConf.create(payload["config"])
    split_config = evaluation_config(base_config, split)
    task = str(split_config.evaluation[split].tasks[0])
    OmegaConf.update(split_config, "dataset.include_tasks", [task], merge=False)
    dataset = make_v2_dataset(split_config)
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
    tokenizer = getattr(policy.backbone, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("SigLIP tokenizer is required for language sensitivity probe")
    max_length = int(base_config.dataset.get("role_max_length", 64))
    plans = _build_conditions(train_plans_path)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    action_accs = {name: _new_action_acc() for name in CONDITIONS}
    diff_acc: dict[str, dict[str, float]] = {
        name: {"raw_sum": 0.0, "raw_count": 0.0, "norm_sum": 0.0, "frame_count": 0.0}
        for name in CONDITIONS
    }
    token_sums: dict[str, dict[str, float]] = {
        name: {"source": 0.0, "target": 0.0, "task": 0.0, "scene_max": 0.0, "frames": 0.0}
        for name in CONDITIONS
    }
    attention_sums: dict[str, dict[str, float]] = {
        name: {
            "source_l1": 0.0,
            "target_l1": 0.0,
            "task_l1": 0.0,
            "source_cos": 0.0,
            "target_cos": 0.0,
            "scene_attn_max": 0.0,
            "source_scene_mass": 0.0,
            "target_scene_mass": 0.0,
            "task_scene_mass": 0.0,
            "frames": 0.0,
        }
        for name in CONDITIONS
    }
    sample_attention: dict[str, dict[str, Any]] = {}
    sample_rgb = None
    sample_row: dict[str, Any] = {}
    probe_done = 0
    probe_frame_count = 0
    batches = 0
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            if sample_rgb is None:
                raw_frames = batch["pixel_values"]
                sample_rgb = raw_frames[0, 0].permute(1, 2, 0).detach().cpu().numpy()
            inputs = prepare_batch(batch, policy, split_config, device)
            current_batch = int(inputs["pixel_values"].shape[0])
            semantic_inputs = {
                "correct": _correct_semantic_inputs(inputs),
                "empty": _empty_semantic_inputs(current_batch, tokenizer, max_length, device),
            }
            for name in ("shuffled_object", "counterfactual_skill"):
                plan = plans[name]
                semantic_inputs[name] = _plan_semantic_inputs(
                    plan, current_batch, tokenizer, max_length, device  # type: ignore[arg-type]
                )

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                vision = policy.backbone.encode_vision(
                    inputs["pixel_values"],
                    pixel_attention_mask=inputs.get("pixel_attention_mask"),
                    spatial_shapes=inputs.get("spatial_shapes"),
                )
                robot = policy.state_encoder(policy.normalize_state(inputs["state"]))
                target_raw = inputs["action_sequence"].detach().float()
                mask = inputs["action_mask"].detach().bool()
                # Baseline semantics/tokens for the "correct" condition.
                correct_outputs: dict[str, Any] = {}
                for name in CONDITIONS:
                    semantics = policy.encode_semantics(**semantic_inputs[name])
                    if name == "correct":
                        # Retain semantics for token comparisons performed below.
                        correct_outputs["semantics"] = semantics
                    else:
                        correct_semantics = correct_outputs["semantics"]
                        token_deltas = {
                            "source": float((semantics[:, 0] - correct_semantics[:, 0]).norm(dim=-1).mean()),
                            "target": float((semantics[:, 1] - correct_semantics[:, 1]).norm(dim=-1).mean()),
                            "task": float((semantics[:, 2] - correct_semantics[:, 2]).norm(dim=-1).mean()),
                        }
                        token_sums[name]["source"] += token_deltas["source"] * current_batch
                        token_sums[name]["target"] += token_deltas["target"] * current_batch
                        token_sums[name]["task"] += token_deltas["task"] * current_batch
                        token_sums[name]["frames"] += current_batch

                    is_probe = probe_done < probe_batches and batch_index < probe_batches
                    if is_probe and name == "correct":
                        probe_frame_count += current_batch
                    fused = policy.fusion(
                        vision.patch_tokens, semantics, vision.mask, return_attention=is_probe
                    )
                    joint = torch.cat(
                        [
                            fused["source"],
                            fused["target"],
                            fused["scene"],
                            fused["task"],
                            robot["flat"],
                        ],
                        dim=-1,
                    )
                    action_norm = policy.action_head(joint)
                    if is_probe:
                        correct_outputs.setdefault("probe", {})[name] = {
                            "semantics": semantics,
                            "fused": fused,
                            "action": action_norm,
                        }
                        if name != "correct":
                            ref = correct_outputs["probe"]["correct"]
                            token_sums[name]["scene_max"] += float(
                                (fused["scene"] - ref["fused"]["scene"]).abs().max().item()
                            ) * current_batch
                        # Attention summaries over the last fusion layer.
                        role_attention = fused["role_attention"]
                        if role_attention is not None:
                            # [B, 3, 1 + N] -> mean over batch, exclude scene token.
                            patch_attn = role_attention[:, :, 1:]
                            patch_mass = patch_attn.sum(dim=-1)
                            scene_mass = role_attention[:, :, 0]
                            if name == "correct":
                                correct_outputs["probe"]["attention"] = {
                                    "role": role_attention.detach().float()[:, :, 1:],
                                    "scene_mass": scene_mass.detach().float(),
                                    "scene_attention": fused.get("scene_attention"),
                                }
                            else:
                                ref_attn = correct_outputs["probe"]["attention"]
                                attention_sums[name]["source_l1"] += float(
                                    (patch_attn[:, 0] - ref_attn["role"][:, 0]).abs().mean().item()
                                ) * current_batch
                                attention_sums[name]["target_l1"] += float(
                                    (patch_attn[:, 1] - ref_attn["role"][:, 1]).abs().mean().item()
                                ) * current_batch
                                attention_sums[name]["task_l1"] += float(
                                    (patch_attn[:, 2] - ref_attn["role"][:, 2]).abs().mean().item()
                                ) * current_batch
                                attention_sums[name]["source_cos"] += _cosine(
                                    patch_attn[:, 0], ref_attn["role"][:, 0]
                                ) * current_batch
                                attention_sums[name]["target_cos"] += _cosine(
                                    patch_attn[:, 1], ref_attn["role"][:, 1]
                                ) * current_batch
                                attention_sums[name]["frames"] += current_batch
                                attention_sums[name]["scene_attn_max"] = max(
                                    attention_sums[name]["scene_attn_max"],
                                    float(
                                        (
                                            fused["scene_attention"]
                                            - ref_attn["scene_attention"]
                                        )
                                        .abs()
                                        .max()
                                        .item()
                                    ),
                                )
                        for role_index, role_name in enumerate(("source", "target", "task")):
                            attention_sums[name][f"{role_name}_scene_mass"] += float(
                                role_attention[:, role_index, 0].float().mean().item()
                            ) * current_batch
                        if batch_index == 0:
                            sample_attention[name] = {
                                "source": patch_attn[:, 0].detach().float().cpu().numpy(),
                                "target": patch_attn[:, 1].detach().float().cpu().numpy(),
                                "task": patch_attn[:, 2].detach().float().cpu().numpy(),
                                "scene": (
                                    fused["scene_attention"].detach().float().cpu().numpy()
                                    if fused["scene_attention"] is not None
                                    else None
                                ),
                            }
                    if name == "correct":
                        correct_outputs["action_norm"] = action_norm
                    else:
                        ref_norm = correct_outputs["action_norm"]
                        weights = torch.ones(14, device=action_norm.device, dtype=torch.float32)
                        weights[[6, 13]] = 0.2
                        norm_diff = (action_norm.float() - ref_norm.float()).abs()
                        step_diff = (norm_diff * weights).sum(dim=-1) / weights.sum()
                        frame_diff = (step_diff * mask.float()).sum(dim=1) / mask.float().sum(dim=1).clamp_min(1.0)
                        diff_acc[name]["norm_sum"] += float(frame_diff.sum().item())
                        diff_acc[name]["frame_count"] += current_batch
                        ref_raw = policy.denormalize_action(ref_norm).float()
                        raw_pred = policy.denormalize_action(action_norm).float()
                        raw_diff = (raw_pred - ref_raw).abs()
                        diff_acc[name]["raw_sum"] += float(
                            (raw_diff * mask.float().unsqueeze(-1)).sum().item()
                        )
                        diff_acc[name]["raw_count"] += float(mask.float().sum().item()) * 14

                    stats = _batch_action_stats(
                        action_norm,
                        target_raw,
                        mask,
                        policy,
                        policy.gripper_loss_weight,
                    )
                    _accumulate_action(action_accs[name], stats)
                probe_done += 1 if batch_index < probe_batches else 0
            batches += 1
            if batch_index + 1 >= probe_batches and probe_done >= probe_batches:
                pass

    semantics_metrics: dict[str, Any] = {}
    for name in CONDITIONS:
        metrics = _finalize_action(action_accs[name])
        entry: dict[str, Any] = {
            "action_normalized_weighted_l1": metrics["action_normalized_weighted_l1"],
            "action_raw_mae": metrics["action_raw_mae"],
            "gripper_accuracy": metrics["gripper_accuracy"],
            "diff_vs_correct_normalized_l1": (
                diff_acc[name]["norm_sum"] / max(1.0, diff_acc[name]["frame_count"])
                if name != "correct"
                else 0.0
            ),
            "diff_vs_correct_raw_mae": (
                diff_acc[name]["raw_sum"] / max(1.0, diff_acc[name]["raw_count"])
                if name != "correct"
                else 0.0
            ),
        }
        semantics_metrics[name] = entry

    probe_summary: dict[str, Any] = {}
    if probe_done > 0:
        # Only the non-correct conditions accumulate token/attention deltas.
        for name in CONDITIONS:
            if name == "correct":
                continue
            token_frames = token_sums[name]["frames"]
            attention_frames = attention_sums[name]["frames"]
            if token_frames <= 0:
                continue
            probe_summary[name] = {
                "frames": int(token_frames),
                "semantic_token_l2_vs_correct": {
                    "source": token_sums[name]["source"] / token_frames,
                    "target": token_sums[name]["target"] / token_frames,
                    "task": token_sums[name]["task"] / token_frames,
                    "scene_max_abs": token_sums[name]["scene_max"] / token_frames,
                },
                "attention_vs_correct": {
                    "source_l1": attention_sums[name]["source_l1"] / max(1.0, attention_frames),
                    "target_l1": attention_sums[name]["target_l1"] / max(1.0, attention_frames),
                    "task_l1": attention_sums[name]["task_l1"] / max(1.0, attention_frames),
                    "source_cosine": attention_sums[name]["source_cos"] / max(1.0, attention_frames),
                    "target_cosine": attention_sums[name]["target_cos"] / max(1.0, attention_frames),
                    "scene_attention_max_abs": attention_sums[name]["scene_attn_max"],
                },
                "scene_attention_mass": {
                    "source": attention_sums[name]["source_scene_mass"] / max(1.0, attention_frames),
                    "target": attention_sums[name]["target_scene_mass"] / max(1.0, attention_frames),
                    "task": attention_sums[name]["task_scene_mass"] / max(1.0, attention_frames),
                },
            }
        # Save raw attention maps for the first probe sample of each condition.
        sample_attention_dir = attention_dir / variant
        sample_attention_dir.mkdir(parents=True, exist_ok=True)
        for name, arrays in sample_attention.items():
            payload_npz = {key: value for key, value in arrays.items() if value is not None}
            np.savez_compressed(sample_attention_dir / f"sample0_{name}.npz", **payload_npz)
        if sample_rgb is not None:
            np.save(sample_attention_dir / "sample0_rgb.npy", sample_rgb)

    return {
        "variant": variant,
        "checkpoint": str(checkpoint.resolve()),
        "split": split,
        "task": task,
        "conditions": {
            "correct": "validation plan (press switch; arm both)",
            "empty": "'source/target/goal: none' phrases, zero field IDs",
            "shuffled_object": "training click_bell plan (press bell)",
            "counterfactual_skill": "synthetic pick-switch plan (same object, different skill)",
        },
        "batches": batches,
        "frames": sum(item["frames"] for item in action_accs.values()) // len(CONDITIONS),
        "action_metrics": semantics_metrics,
        "probe_frames": int(probe_frame_count),
        "probe": probe_summary,
        "sample_attention_dir": str((attention_dir / variant).resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_v2", "no_jepa", "no_next_action", "no_language", "frozen_backbones"],
    )
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--probe_batches", type=int, default=4)
    parser.add_argument(
        "--train_plans",
        default="experiments/robotwin_v2/plans/robotwin_task_plans_train_mini.json",
    )
    parser.add_argument(
        "--output_dir", default="experiments/robotwin_v2/results/mini_ablations/v21"
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    attention_dir = output_dir / "attention_maps"
    device = torch.device(args.device)
    all_results: dict[str, Any] = {"variants": {}}
    for variant in args.variants:
        checkpoint = Path(args.save_dir) / variant / "best.pt"
        print(f"[language] variant={variant} checkpoint={checkpoint}", flush=True)
        result = probe_variant(
            variant,
            checkpoint,
            train_plans_path=Path(args.train_plans),
            split=args.split,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_batches=args.max_batches,
            probe_batches=args.probe_batches,
            attention_dir=attention_dir,
        )
        all_results["variants"][variant] = result
    output = output_dir / "language_sensitivity.json"
    output.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
