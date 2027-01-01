"""Gradient-cosine diagnostic between V2 action, next-action and JEPA losses.

Computes per-batch cosine similarity between the gradients of the action,
next-action and JEPA losses with respect to shared trainable parameters
(semantic encoder, fusion adapter, state encoder and trainable vision blocks)
on the held-out validation split.  A negative cosine is consistent with direct
gradient conflict, but does not by itself prove it caused the observed action
degradation.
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
from .metrics import evaluation_config
from .train_v2 import apply_stage, prepare_batch, sync_frozen_eval


def _pair_cosine(
    left_grads: list[torch.Tensor | None],
    right_grads: list[torch.Tensor | None],
) -> float | None:
    """Cosine over parameters for which both losses produced a gradient."""
    left_tensors = []
    right_tensors = []
    for left, right in zip(left_grads, right_grads):
        if left is None or right is None:
            continue
        left_tensors.append(left.detach().float().reshape(-1))
        right_tensors.append(right.detach().float().reshape(-1))
    if not left_tensors:
        return None
    a = torch.cat(left_tensors)
    b = torch.cat(right_tensors)
    denom = a.norm() * b.norm()
    if float(denom) == 0.0:
        return None
    return float((a * b).sum() / denom)


def _pair_cosines(
    grads: dict[str, list[torch.Tensor | None]],
) -> dict[str, float | None]:
    overall: dict[str, float | None] = {}
    pairs = (("action", "jepa"), ("action", "next_action"), ("jepa", "next_action"))
    for left, right in pairs:
        name = f"{left}_vs_{right}"
        overall[name] = _pair_cosine(grads[left], grads[right])
    return overall


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="full_v2")
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_batches", type=int, default=10)
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v21/gradient_conflict.json",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint = Path(args.save_dir) / args.variant / "best.pt"
    policy, payload = load_v2_checkpoint(checkpoint, device=device)
    base_config = OmegaConf.create(payload["config"])
    stage_name = (payload.get("metadata") or {}).get("stage")
    stages = list(base_config.training.stages)
    stage = next((item for item in stages if str(item.name) == str(stage_name)), stages[-1])
    apply_stage(policy, stage)
    policy.train()
    sync_frozen_eval(policy)
    split_config = evaluation_config(base_config, args.split)
    task = str(split_config.evaluation[args.split].tasks[0])
    OmegaConf.update(split_config, "dataset.include_tasks", [task], merge=False)
    dataset = make_v2_dataset(split_config)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=v2_collate_fn,
        persistent_workers=False,
    )
    modules = {
        "semantic": policy.semantic_encoder,
        "fusion": policy.fusion,
        "state": policy.state_encoder,
        "vision": policy.backbone.model.vision_model,
    }
    pairs = (("action", "jepa"), ("action", "next_action"), ("jepa", "next_action"))
    pair_rows: dict[str, list[float]] = {f"{a}_vs_{b}": [] for a, b in pairs}
    module_rows: dict[str, dict[str, list[float]]] = {
        name: {f"{a}_vs_{b}": [] for a, b in pairs} for name in modules
    }
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    batches = 0
    for batch_index, batch in enumerate(loader):
        if args.max_batches > 0 and batch_index >= args.max_batches:
            break
        inputs = prepare_batch(batch, policy, split_config, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            output = policy(**inputs)
        losses = output["losses"]
        if "action" not in losses or "jepa" not in losses:
            continue
        loss_tensors = {
            "action": losses["action"],
            "next_action": losses.get("next_action"),
            "jepa": losses["jepa"],
        }
        shared_params = []
        param_module: list[str] = []
        for name, module in modules.items():
            for parameter in module.parameters():
                if parameter.requires_grad:
                    shared_params.append(parameter)
                    param_module.append(name)
        grads: dict[str, list[torch.Tensor | None]] = {}
        for name in ("action", "next_action"):
            if loss_tensors[name] is None:
                grads[name] = [None] * len(shared_params)
                continue
            grads[name] = list(
                torch.autograd.grad(
                    loss_tensors[name],
                    shared_params,
                    retain_graph=True,
                    allow_unused=True,
                )
            )
        grads["jepa"] = list(
            torch.autograd.grad(
                loss_tensors["jepa"],
                shared_params,
                retain_graph=False,
                allow_unused=True,
            )
        )
        overall = _pair_cosines(grads)
        for pair_name, value in overall.items():
            if value is not None:
                pair_rows[pair_name].append(value)
        for module_name in modules:
            indices = [i for i, name in enumerate(param_module) if name == module_name]
            for left, right in pairs:
                pair_name = f"{left}_vs_{right}"
                left_grads = [grads[left][i] for i in indices]
                right_grads = [grads[right][i] for i in indices]
                value = _pair_cosine(left_grads, right_grads)
                if value is not None:
                    module_rows[module_name][pair_name].append(value)
        batches += 1

    def _stats(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"n": 0, "mean": None, "median": None, "negative_fraction": None}
        return {
            "n": len(values),
            "mean": float(sum(values) / len(values)),
            "median": float(sorted(values)[len(values) // 2]),
            "negative_fraction": float(sum(1 for value in values if value < 0) / len(values)),
        }

    result = {
        "variant": args.variant,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_epoch": payload.get("epoch"),
        "stage": stage_name,
        "split": args.split,
        "task": task,
        "batches": batches,
        "shared_parameters": {
            name: int(sum(p.numel() for p in module.parameters() if p.requires_grad))
            for name, module in modules.items()
        },
        "losses_compared": "unweighted action L1, next-action L1 and JEPA MSE terms from forward()",
        "overall": {pair: _stats(values) for pair, values in pair_rows.items()},
        "by_module": {
            module: {pair: _stats(values) for pair, values in pairs_dict.items()}
            for module, pairs_dict in module_rows.items()
        },
        "note": (
            "Cosine computed per batch on shared trainable parameters. Negative values "
            "are consistent with gradient conflict; use as a diagnostic, not proof."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
