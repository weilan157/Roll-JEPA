"""Small CPU fixtures for the fusion tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from omegaconf import OmegaConf

from models.policy import CNNBPTTPolicy

from ..schema import StructuredCondition


def make_tiny_config(norm_stats_path: str | Path, *, embed_dim: int = 16):
    return OmegaConf.create({
        "common": {
            "action_dim": 7,
            "state_dim": 7,
            "action_chunk_size": 4,
        },
        "dataset": {
            "norm_stats_path": str(norm_stats_path),
            "camera_names": ["robot0_eye_in_hand"],
            "image_size": [64, 64],
        },
        "model": {
            "use_proprio": True,
            "vision_encoder": {
                "type": "resnet18", "pretrained": False, "unfreeze_epoch": 1,
            },
            "adapter": {"query_num": 1, "depth": 1, "num_heads": 4},
            "embed_dim": embed_dim,
            "vision_dropout": 0.0,
            "action_dropout": 0.0,
            "future_feature_dropout": 0.0,
            "action_mlp": {"hidden_dims": [24, 24]},
            "future_feature_bptt": {"steps": 2, "action_chunk_size": 2},
            "future_feature_mlp": {"hidden_dims": [24, 24]},
        },
        "training": {
            "action_loss": "l1",
            "future_feature_loss": "mse",
            "lambda_next_action": 1.0,
            "lambda_future_feature": 1.0,
            "use_action_mask": True,
            "betas": [0.9, 0.99],
            "weight_decay": 0.01,
            "grad_clip_norm": 1.0,
        },
    })


def make_tiny_model(
    tmp_path: Path,
    task_names: Sequence[str] = ("task_a", "task_b", "task_c"),
    *,
    embed_dim: int = 16,
    seed: int = 0,
):
    torch.manual_seed(seed)
    stats = {
        "libero": {
            "action": {"min": [-1.0] * 7, "max": [1.0] * 7},
            "proprio": {"min": [-2.0] * 7, "max": [2.0] * 7},
        }
    }
    stats_path = tmp_path / "tiny_stats.json"
    stats_path.write_text(json.dumps(stats))
    config = make_tiny_config(stats_path, embed_dim=embed_dim)
    model = CNNBPTTPolicy(config, list(task_names), str(stats_path))
    model.eval()
    return config, model


def sample_conditions() -> list[StructuredCondition]:
    return [
        StructuredCondition.from_dict({
            "steps": [{
                "skill": "pick", "source": "red bowl", "target": "none",
                "relation": "none", "direction": "none", "gripper": "close",
                "speed": 0.5,
            }]
        }),
        StructuredCondition.from_dict({
            "steps": [
                {
                    "skill": "pick", "source": "red bowl", "target": "none",
                    "relation": "none", "direction": "none", "gripper": "close",
                    "speed": None,
                },
                {
                    "skill": "place", "source": "red bowl", "target": "blue plate",
                    "relation": "on", "direction": "none", "gripper": "open",
                    "speed": 0.25,
                },
            ]
        }),
        StructuredCondition.from_dict({
            "steps": [{
                "skill": "push", "source": "blue plate", "target": "shelf",
                "relation": "next_to", "direction": "right", "gripper": "none",
                "speed": None,
            }]
        }),
    ]


def make_batch(
    *, cameras: int = 1, image_size: tuple[int, int] = (64, 64),
    batch: int = 2, task_ids: Sequence[int] = (0, 2),
):
    generator = torch.Generator().manual_seed(123)
    return {
        "pixel_values": torch.randint(
            0, 256, (batch, cameras, 3, *image_size), dtype=torch.uint8,
            generator=generator,
        ),
        "future_pixel_values": torch.randint(
            0, 256, (batch, cameras, 3, *image_size), dtype=torch.uint8,
            generator=generator,
        ),
        "state": torch.randn(batch, 7, generator=generator) * 0.2,
        "future_state": torch.randn(batch, 7, generator=generator) * 0.2,
        "task_id": torch.tensor(task_ids, dtype=torch.long),
        "action_sequence": torch.randn(batch, 4, 7, generator=generator) * 0.3,
        "action_mask": torch.ones(batch, 4, dtype=torch.bool),
        "next_action_sequence": torch.randn(batch, 4, 7, generator=generator) * 0.3,
        "next_action_mask": torch.ones(batch, 4, dtype=torch.bool),
        "future_observation_mask": torch.ones(batch, dtype=torch.bool),
    }
