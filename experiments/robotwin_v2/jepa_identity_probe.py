"""Compare learned JEPA future-world prediction with an identity baseline.

Identity predicts future_world = current_world.  This diagnostic checks whether
the learned dynamics head actually moves away from the current latent in a
useful direction, or whether JEPA degenerates to a near-identity mapping.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .checkpoint import load_v2_checkpoint
from .data import make_v2_dataset, v2_collate_fn
from .metrics import evaluation_config
from .train_v2 import prepare_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--config", default="experiments/robotwin_v2/configs/robotwin_v2_mini.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/jepa_identity_diagnostic.json",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    policy, payload = load_v2_checkpoint(args.checkpoint, device=device)
    base_config = OmegaConf.load(args.config)
    eval_config = evaluation_config(base_config, args.split)
    dataset = make_v2_dataset(eval_config)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        collate_fn=v2_collate_fn,
        persistent_workers=args.num_workers > 0,
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    scene_dim = int(policy.fusion.model_dim)
    rows: list[dict[str, float]] = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if args.max_batches > 0 and batch_index >= args.max_batches:
                break
            inputs = prepare_batch(batch, policy, eval_config, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                output = policy(**inputs)
            mask = inputs.get("future_observation_mask")
            if mask is None:
                mask = torch.ones(output["world"].shape[0], dtype=torch.bool, device=device)
            mask = mask.to(device=device, dtype=torch.bool)
            predictions = output.get("jepa_predictions")
            if predictions is None or 32 not in predictions or not mask.any():
                continue
            current = output["world"].detach().float()
            target = output["future_world"].detach().float()
            prediction = predictions[32].detach().float()
            identity_mse = (current - target).pow(2).mean(dim=-1)[mask]
            learned_mse = (prediction - target).pow(2).mean(dim=-1)[mask]
            identity_cos = F.cosine_similarity(current, target, dim=-1)[mask]
            learned_cos = F.cosine_similarity(prediction, target, dim=-1)[mask]
            id_scene = (current[..., :scene_dim] - target[..., :scene_dim]).pow(2).mean(dim=-1)[mask]
            id_robot = (current[..., scene_dim:] - target[..., scene_dim:]).pow(2).mean(dim=-1)[mask]
            lr_scene = (prediction[..., :scene_dim] - target[..., :scene_dim]).pow(2).mean(dim=-1)[mask]
            lr_robot = (prediction[..., scene_dim:] - target[..., scene_dim:]).pow(2).mean(dim=-1)[mask]
            rows.append(
                {
                    "frames": int(mask.sum().item()),
                    "identity_mse": float(identity_mse.mean().item()),
                    "identity_cosine": float(identity_cos.mean().item()),
                    "learned_mse": float(learned_mse.mean().item()),
                    "learned_cosine": float(learned_cos.mean().item()),
                    "identity_scene_mse": float(id_scene.mean().item()),
                    "identity_robot_mse": float(id_robot.mean().item()),
                    "learned_scene_mse": float(lr_scene.mean().item()),
                    "learned_robot_mse": float(lr_robot.mean().item()),
                    "prediction_delta_rmse": float(
                        (prediction - current).pow(2).mean().sqrt().item()
                    ),
                }
            )
    if not rows:
        raise RuntimeError("No valid future frames were evaluated")
    frames = sum(row["frames"] for row in rows)
    payload_out = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "split": args.split,
        "max_batches": args.max_batches,
        "device": str(device),
        "batches_with_valid_future": len(rows),
        "frames_evaluated": frames,
        "identity_future_equals_current_mse": sum(
            row["identity_mse"] * row["frames"] for row in rows
        )
        / frames,
        "identity_future_equals_current_cosine": sum(
            row["identity_cosine"] * row["frames"] for row in rows
        )
        / frames,
        "learned_jepa_mse": sum(row["learned_mse"] * row["frames"] for row in rows) / frames,
        "learned_jepa_cosine": sum(row["learned_cosine"] * row["frames"] for row in rows)
        / frames,
        "mean_prediction_delta_rmse": sum(row["prediction_delta_rmse"] for row in rows)
        / len(rows),
        "scene_dim": scene_dim,
        "robot_dim": int(output["world"].shape[-1]) - scene_dim,
        "identity_scene_mse": sum(row["identity_scene_mse"] * row["frames"] for row in rows)
        / frames,
        "identity_robot_mse": sum(row["identity_robot_mse"] * row["frames"] for row in rows)
        / frames,
        "learned_scene_mse": sum(row["learned_scene_mse"] * row["frames"] for row in rows)
        / frames,
        "learned_robot_mse": sum(row["learned_robot_mse"] * row["frames"] for row in rows)
        / frames,
        "note": (
            "future_world is the target encoded by the same student encoder; identity "
            "predicts future_world=current world. Larger delta RMSE means the dynamics "
            "head moves away from the current world."
        ),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload_out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload_out, indent=2))
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
