"""Real-weight SigLIP 2 + V2 policy probe (GPU/CPU latency and memory).

Usage:
    .venv/bin/python -m experiments.robotwin_v2.probe_siglip \
        --config experiments/robotwin_v2/configs/robotwin_v2.yaml \
        --siglip /home/weiqi/models/SigLIP2-base --device cuda

This requires the downloaded weights but no RoboTwin data/simulator.  It checks
the fixed-resolution SigLIP path, role-phrase EOS pooling, and one V2 policy
forward/backward with synthetic tensors.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from omegaconf import OmegaConf

from experiments.robotwin_v2.backbone import SigLIP2Backbone
from experiments.robotwin_v2.image import prepare_siglip_batch
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.schema import TaskPlan
from experiments.robotwin_v2.text import (
    build_role_phrases,
    collate_field_ids,
    tokenize_role_phrases,
)

PLAN = TaskPlan.from_dict(
    {
        "goal": "put the red block on the blue target",
        "steps": [
            {"skill": "pick", "arm": "left", "source": "red block"},
            {
                "skill": "place",
                "arm": "left",
                "source": "red block",
                "target": "blue target",
                "relation": "on",
            },
        ],
    }
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(fn, warmup: int = 2, repeats: int = 5):
    for _ in range(warmup):
        fn()
    _sync(torch.device("cuda"))
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    _sync(torch.device("cuda"))
    return (time.perf_counter() - start) * 1000.0 / repeats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/robotwin_v2/configs/robotwin_v2.yaml")
    parser.add_argument("--siglip", default="/home/weiqi/models/SigLIP2-base")
    parser.add_argument("--device", default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="experiments/robotwin_v2/runs/probe_siglip.json")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = OmegaConf.load(args.config)
    start = time.perf_counter()
    backbone = SigLIP2Backbone.from_pretrained(args.siglip, device=device).eval()
    load_seconds = time.perf_counter() - start
    params = backbone.parameter_summary()
    print(
        f"loaded arch={backbone.architecture} naflex={backbone.is_naflex} "
        f"vision_dim={backbone.vision_dim} text_dim={backbone.text_dim} "
        f"params={params} load_s={load_seconds:.1f}",
        flush=True,
    )

    # Fixed-resolution processor outputs only pixel_values; NaFlex also returns
    # mask/spatial tensors.  The backbone accepts either.
    batch_sizes = (1, 4)
    result = {
        "architecture": backbone.architecture,
        "naflex": bool(backbone.is_naflex),
        "vision_dim": backbone.vision_dim,
        "text_dim": backbone.text_dim,
        "parameters": params,
        "load_seconds": load_seconds,
        "vision_ms": {},
        "text_ms": {},
        "policy": {},
    }
    prompt = "source object: red block; target: blue target; relation: on; skill: place; arm: left; goal: put the red block on the blue target"
    for batch in batch_sizes:
        frames = torch.randint(0, 256, (batch, 1, 3, 240, 320), dtype=torch.uint8)
        inputs = prepare_siglip_batch(backbone, frames)
        with torch.inference_mode():
            def vision_fn():
                return backbone.encode_vision(**inputs)
            ms = _timed(vision_fn, repeats=args.repeats)
            features = backbone.encode_vision(**inputs)
        result["vision_ms"][str(batch)] = ms
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            with torch.inference_mode():
                for _ in range(3):
                    backbone.encode_vision(**inputs)
            result.setdefault("vision_peak_gb", {})[str(batch)] = (
                torch.cuda.max_memory_allocated(device) / 1024**3
            )
        phrases = [build_role_phrases(PLAN, 1) for _ in range(batch)]
        tokenized = tokenize_role_phrases(backbone.tokenizer, phrases, max_length=64)
        ids = tokenized["input_ids"].reshape(batch * 3, -1).to(device)
        mask = tokenized["attention_mask"].reshape(batch * 3, -1).to(device)
        with torch.inference_mode():
            def text_fn():
                return backbone.encode_text(ids, mask)
            text_ms = _timed(text_fn, repeats=args.repeats)
            text_features = backbone.encode_text(ids, mask)
        result["text_ms"][str(batch)] = text_ms
        result.setdefault("text_peak_gb", {})[str(batch)] = (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        )
        print(
            f"batch={batch} vision_patch={tuple(features.patch_tokens.shape)} "
            f"vision_ms={ms:.2f} text_pooled={tuple(text_features.pooled.shape)} text_ms={text_ms:.2f}",
            flush=True,
        )

    # One policy forward/backward with batch 1, stage-1 freezing (vision/text frozen).
    batch = 1
    policy = build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((14,), -1.0),
        action_max=torch.ones(14),
        state_min=torch.full((16,), -1.0),
        state_max=torch.ones(16),
        device=device,
    )
    backbone.set_vision_frozen(True)
    backbone.set_text_frozen(True)
    policy.train()
    frames = torch.randint(0, 256, (batch, 1, 3, 240, 320), dtype=torch.uint8)
    inputs = prepare_siglip_batch(backbone, frames)
    phrases = [build_role_phrases(PLAN, 1) for _ in range(batch)]
    tokenized = tokenize_role_phrases(backbone.tokenizer, phrases, max_length=64)
    field_ids = collate_field_ids(
        [{"skill": 1, "arm": 0, "relation": 1, "direction": 0, "from_arm": 0, "to_arm": 0}]
    )
    kwargs = {
        "pixel_values": inputs["pixel_values"],
        "state": torch.randn(batch, 16, device=device),
        "role_input_ids": tokenized["input_ids"].to(device),
        "role_attention_mask": tokenized["attention_mask"].to(device),
        "field_ids": {key: value.to(device) for key, value in field_ids.items()},
        "action_sequence": torch.randn(batch, 32, 14, device=device).clamp(-1, 1),
        "action_mask": torch.ones(batch, 32, dtype=torch.bool, device=device),
        "future_pixel_values": inputs["pixel_values"],
        "future_state": torch.randn(batch, 16, device=device),
        "next_action_sequence": torch.randn(batch, 32, 14, device=device).clamp(-1, 1),
        "next_action_mask": torch.ones(batch, 32, dtype=torch.bool, device=device),
        "future_observation_mask": torch.ones(batch, dtype=torch.bool, device=device),
        "progress_labels": torch.zeros(batch, dtype=torch.long, device=device),
    }
    for key in ("pixel_attention_mask", "spatial_shapes"):
        if key in inputs:
            kwargs[key] = inputs[key]
            kwargs["future_" + key] = inputs[key]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    policy.zero_grad(set_to_none=True)
    start = time.perf_counter()
    output = policy(**kwargs)
    loss = output["loss"]
    loss.backward()
    _sync(device)
    step_seconds = time.perf_counter() - start
    result["policy"] = {
        "params_total": int(sum(p.numel() for p in policy.parameters())),
        "trainable_stage1": int(sum(p.numel() for p in policy.parameters() if p.requires_grad)),
        "loss": float(loss.detach()),
        "forward_backward_seconds": step_seconds,
        "peak_gb": (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else 0.0
        ),
        "action_shape": list(output["action"].shape),
    }
    print("policy:", json.dumps(result["policy"], indent=2), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
