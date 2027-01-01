"""Action-conditioning and latent-split diagnostics for Roll-JEPA V2 JEPA.

For each validation frame the dynamics predictor is run with:

- correct expert action chunk;
- all-zero actions;
- batch-shuffled actions;
- time-reversed actions;
- first action repeated;
- the policy's own predicted action chunk.

It reports MSE/cosine on the full world latent and separately on Scene (384-d)
and Robot-state (256-d) subspaces, over frames with a valid future observation.
This tests whether JEPA actually uses action information, and whether any signal
is limited to predicting the robot's own state.  It is a diagnostic, not proof.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .checkpoint import load_v2_checkpoint
from .data import make_v2_dataset, v2_collate_fn
from .metrics import evaluation_config
from .train_v2 import prepare_batch

PERTURBATIONS = (
    "correct",
    "zero",
    "shuffled_batch",
    "reversed_time",
    "repeat_first",
    "policy_prediction",
)
HORIZON = 32


def _accumulate(
    totals: dict[str, dict[str, float]],
    condition: str,
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    scene_dim: int,
) -> None:
    if not bool(mask.any()):
        return
    prediction = prediction.detach().float()
    target = target.detach().float()
    mask = mask.bool()
    count = float(mask.sum().item())
    splits = {
        "world": (slice(None),),
        "scene": (slice(0, scene_dim),),
        "robot": (slice(scene_dim, prediction.shape[-1]),),
    }
    bucket = totals.setdefault(
        condition,
        {
            "world_mse_sum": 0.0,
            "world_cos_sum": 0.0,
            "scene_mse_sum": 0.0,
            "scene_cos_sum": 0.0,
            "robot_mse_sum": 0.0,
            "robot_cos_sum": 0.0,
            "frames": 0.0,
        },
    )
    for name, (slicer,) in splits.items():
        pred = prediction[..., slicer]
        tgt = target[..., slicer]
        mse = (pred - tgt).pow(2).mean(dim=-1)
        cos = F.cosine_similarity(pred, tgt, dim=-1)
        bucket[f"{name}_mse_sum"] += float((mse * mask).sum().item())
        bucket[f"{name}_cos_sum"] += float((cos * mask).sum().item())
    bucket["frames"] += count


def _finalize(totals: dict[str, dict[str, float]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for condition, bucket in totals.items():
        frames = max(1.0, bucket["frames"])
        output[condition] = {
            "frames": int(bucket["frames"]),
            "world": {
                "mse": bucket["world_mse_sum"] / frames,
                "cosine": bucket["world_cos_sum"] / frames,
            },
            "scene": {
                "mse": bucket["scene_mse_sum"] / frames,
                "cosine": bucket["scene_cos_sum"] / frames,
            },
            "robot": {
                "mse": bucket["robot_mse_sum"] / frames,
                "cosine": bucket["robot_cos_sum"] / frames,
            },
        }
    return output


def probe_task(
    policy: Any,
    task_config: Any,
    task: str,
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    use_bf16: bool,
    max_batches: int,
) -> dict[str, Any]:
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
    totals: dict[str, dict[str, float]] = {}
    batches = 0
    scene_dim = int(policy.fusion.model_dim)
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break
            inputs = prepare_batch(batch, policy, task_config, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                output = policy(**inputs)
            future_mask = inputs.get("future_observation_mask")
            if future_mask is None:
                future_mask = torch.ones(
                    output["future_world"].shape[0], dtype=torch.bool, device=device
                )
            future_mask = future_mask.to(device=device, dtype=torch.bool)
            if not bool(future_mask.any()):
                batches += 1
                continue
            world = output["world"].detach().float()
            future_world = output["future_world"].detach().float()
            normalized_action = policy.normalize_action(inputs["action_sequence"]).detach().float()
            batch_size_actual = normalized_action.shape[0]
            conditions = {
                "correct": normalized_action,
                "zero": torch.zeros_like(normalized_action),
                "reversed_time": torch.flip(normalized_action, dims=(1,)),
                "repeat_first": normalized_action[:, :1, :].expand_as(normalized_action),
                "policy_prediction": output["action"].detach().float(),
            }
            if batch_size_actual > 1:
                conditions["shuffled_batch"] = torch.roll(normalized_action, shifts=1, dims=0)
            else:
                # A single-sample batch cannot be shuffled; duplicate correct as a
                # conservative placeholder and mark it in the output.
                conditions["shuffled_batch"] = normalized_action
            predictions = {}
            for name, condition in conditions.items():
                predictions[name] = policy.dynamics(world, condition)
            for name in PERTURBATIONS:
                if name not in predictions:
                    continue
                prediction = predictions[name][HORIZON]
                _accumulate(
                    totals,
                    name,
                    prediction,
                    future_world,
                    future_mask,
                    scene_dim,
                )
            batches += 1
    summary: dict[str, Any] = {
        "task": task,
        "batches": batches,
        "scene_dim": scene_dim,
        "robot_dim": int(output["world"].shape[-1]) - scene_dim,
        "conditions": _finalize(totals),
        "note": (
            "All dynamics calls use the same current world latent and future target; "
            "only the action condition changes. shuffled_batch is a placeholder for "
            "single-sample batches. Scene/Robot MSE are split by the world latent layout "
            "[scene(384); robot_state(256)]."
        ),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["full_v2", "no_next_action", "no_language", "frozen_backbones"],
    )
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument(
        "--output_dir", default="experiments/robotwin_v2/results/mini_ablations/v21"
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, Any] = {"variants": {}, "split": args.split}
    for variant in args.variants:
        checkpoint = Path(args.save_dir) / variant / "best.pt"
        print(f"[jepa-action] variant={variant} checkpoint={checkpoint}", flush=True)
        policy, payload = load_v2_checkpoint(checkpoint, device=device)
        base_config = OmegaConf.create(payload["config"])
        split_config = evaluation_config(base_config, args.split)
        tasks = list(split_config.evaluation[args.split].tasks)
        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        by_task: dict[str, Any] = {}
        for task in tasks:
            task_config = OmegaConf.create(OmegaConf.to_container(split_config, resolve=True))
            OmegaConf.update(task_config, "dataset.include_tasks", [task], merge=False)
            by_task[task] = probe_task(
                policy,
                task_config,
                task,
                device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                use_bf16=use_bf16,
                max_batches=args.max_batches,
            )
            print(f"[jepa-action] {variant} {task} done", flush=True)
        all_results["variants"][variant] = {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_epoch": payload.get("epoch"),
            "by_task": by_task,
        }
    output = output_dir / "jepa_action_probe.json"
    output.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
