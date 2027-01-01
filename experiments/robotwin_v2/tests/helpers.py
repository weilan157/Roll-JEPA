"""Small CPU fixtures for Roll-JEPA V2 tests (no pretrained weights needed)."""

from __future__ import annotations

import math

import torch
from omegaconf import OmegaConf
from transformers import (
    Siglip2Config,
    Siglip2Model,
    Siglip2TextConfig,
    Siglip2VisionConfig,
    SiglipConfig,
    SiglipModel,
    SiglipTextConfig,
    SiglipVisionConfig,
)

from experiments.robotwin_v2.backbone import SigLIP2Backbone
from experiments.robotwin_v2.policy import build_v2_policy

PATCH_SIZE = 16
VISION_HIDDEN = 32
TEXT_HIDDEN = 32
NUM_PATCHES = 16
PATCH_DIM = 3 * PATCH_SIZE * PATCH_SIZE
ACTION_DIM = 14
STATE_DIM = 16
CHUNK = 32


def make_tiny_backbone(seed: int = 7) -> SigLIP2Backbone:
    torch.manual_seed(seed)
    config = Siglip2Config(
        vision_config=Siglip2VisionConfig(
            hidden_size=VISION_HIDDEN,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=PATCH_SIZE,
            num_channels=3,
            image_size=64,
            num_patches=NUM_PATCHES,
        ),
        text_config=Siglip2TextConfig(
            vocab_size=128,
            hidden_size=TEXT_HIDDEN,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=16,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        ),
    )
    model = Siglip2Model(config).eval()
    return SigLIP2Backbone(model)


def make_tiny_fixed_backbone(seed: int = 11) -> SigLIP2Backbone:
    """Fixed-resolution SiglipModel path (matches the downloaded 224 checkpoint)."""
    torch.manual_seed(seed)
    config = SiglipConfig(
        vision_config=SiglipVisionConfig(
            hidden_size=VISION_HIDDEN,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=PATCH_SIZE,
            num_channels=3,
            image_size=32,
        ),
        text_config=SiglipTextConfig(
            vocab_size=128,
            hidden_size=TEXT_HIDDEN,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=16,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        ),
    )
    model = SiglipModel(config).eval()
    return SigLIP2Backbone(model)


def tiny_config() -> OmegaConf:
    return OmegaConf.create(
        {
            "common": {"action_dim": ACTION_DIM, "state_dim": STATE_DIM, "action_chunk_size": CHUNK},
            "dataset": {"norm_stats_path": "unused-in-tests.json"},
            "model": {
                "use_proprio": True,
                "fusion": {
                    "vision_dim": VISION_HIDDEN,
                    "model_dim": 32,
                    "num_heads": 4,
                    "num_layers": 2,
                    "num_scene_layers": 2,
                    "ffn_dim": 64,
                },
                "semantic": {"dropout": 0.0},
                "state": {"per_arm_dim": 8, "embed_dim": 16, "hidden_dim": 16, "dropout": 0.0},
                "action": {
                    "hidden_dims": [32, 32],
                    "action_chunk_size": CHUNK,
                    "action_dim": ACTION_DIM,
                    "dropout": 0.0,
                },
                "dynamics": {
                    "horizons": [32],
                    "group_size": 8,
                    "action_embed_dim": 16,
                    "hidden_dim": 32,
                    "action_hidden_dim": 32,
                    "dropout": 0.0,
                },
                "progress": {"hidden_dim": 32, "dropout": 0.0},
            },
            "training": {
                "gripper_loss_weight": 0.2,
                "action_loss": "l1",
                "use_action_mask": True,
                "lambdas": {"action": 1.0, "next_action": 1.0, "jepa": 0.5, "progress": 0.1},
            },
        }
    )


def make_tiny_policy(backbone: SigLIP2Backbone | None = None, **kwargs):
    backbone = backbone or make_tiny_backbone()
    action_min = torch.full((ACTION_DIM,), -1.0)
    action_max = torch.ones(ACTION_DIM)
    state_min = torch.full((STATE_DIM,), -1.0)
    state_max = torch.ones(STATE_DIM)
    policy = build_v2_policy(
        tiny_config(),
        backbone=backbone,
        action_min=action_min,
        action_max=action_max,
        state_min=state_min,
        state_max=state_max,
        **kwargs,
    )
    return policy, backbone


def tiny_batch(batch: int = 2, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    batch_size = batch
    spatial_side = int(math.isqrt(NUM_PATCHES))
    pixels = torch.randn(batch_size, NUM_PATCHES, PATCH_DIM, generator=generator)
    vision_mask = torch.ones(batch_size, NUM_PATCHES, dtype=torch.long)
    spatial_shapes = torch.tensor(
        [[spatial_side, spatial_side]] * batch_size, dtype=torch.long
    )
    field_ids = {
        "skill": torch.zeros(batch_size, dtype=torch.long),
        "arm": torch.ones(batch_size, dtype=torch.long),
        "relation": torch.zeros(batch_size, dtype=torch.long),
        "direction": torch.zeros(batch_size, dtype=torch.long),
        "from_arm": torch.zeros(batch_size, dtype=torch.long),
        "to_arm": torch.zeros(batch_size, dtype=torch.long),
    }
    return {
        "pixel_values": pixels,
        "pixel_attention_mask": vision_mask,
        "spatial_shapes": spatial_shapes,
        "phrase_embeddings": torch.randn(
            batch_size, 3, TEXT_HIDDEN, generator=generator
        ),
        "field_ids": field_ids,
        "state": torch.randn(batch_size, STATE_DIM, generator=generator),
        "action_sequence": torch.randn(
            batch_size, CHUNK, ACTION_DIM, generator=generator
        ),
        "action_mask": torch.ones(batch_size, CHUNK, dtype=torch.bool),
        "next_action_sequence": torch.randn(
            batch_size, CHUNK, ACTION_DIM, generator=generator
        ),
        "next_action_mask": torch.ones(batch_size, CHUNK, dtype=torch.bool),
        "future_pixel_values": torch.randn(
            batch_size, NUM_PATCHES, PATCH_DIM, generator=generator
        ),
        "future_pixel_attention_mask": vision_mask,
        "future_spatial_shapes": spatial_shapes,
        "future_state": torch.randn(batch_size, STATE_DIM, generator=generator),
        "future_observation_mask": torch.ones(batch_size, dtype=torch.bool),
        "progress_labels": torch.tensor(
            [1 if index % 2 else 0 for index in range(batch_size)], dtype=torch.long
        ),
    }
