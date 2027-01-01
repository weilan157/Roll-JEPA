"""End-to-end CPU/GPU smoke test for Roll-JEPA V2.

Uses a randomly initialized tiny SigLIP 2 configuration and synthetic RoboTwin-
shaped tensors, so it verifies the full forward/backward/checkpoint path without
requiring the 86M pretrained weights or the RoboTwin dataset.  Real SigLIP
weight and latency verification lives in SIGLIP_AUDIT.md.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from experiments.robotwin_v2.checkpoint import load_v2_checkpoint, save_v2_checkpoint
from experiments.robotwin_v2.policy import build_v2_policy
from experiments.robotwin_v2.tests.helpers import (
    ACTION_DIM,
    STATE_DIM,
    make_tiny_backbone,
    tiny_batch,
    tiny_config,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", default="experiments/robotwin_v2/runs/smoke")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    backbone = make_tiny_backbone()
    config = tiny_config()
    policy = build_v2_policy(
        config,
        backbone=backbone,
        action_min=torch.full((ACTION_DIM,), -1.0),
        action_max=torch.ones(ACTION_DIM),
        state_min=torch.full((STATE_DIM,), -1.0),
        state_max=torch.ones(STATE_DIM),
        device=device,
    )
    policy.train()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    raw_batch = tiny_batch(batch=args.batch_size)
    batch = {
        key: (value.to(device) if torch.is_tensor(value) else {k: v.to(device) for k, v in value.items()})
        for key, value in raw_batch.items()
    }
    before = {key: value.detach().clone() for key, value in policy.action_head.state_dict().items()}
    losses = []
    started = time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        output = policy(**batch)
        loss = output["loss"]
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        print(
            f"step={step + 1} loss={losses[-1]:.5f} "
            + " ".join(f"{key}={float(value.detach()):.4f}" for key, value in output["losses"].items()),
            flush=True,
        )
    elapsed = time.perf_counter() - started
    changed = any(
        not torch.equal(before[key], value.detach())
        for key, value in policy.action_head.state_dict().items()
    )
    if not changed:
        raise RuntimeError("Action head parameters did not change during smoke training")
    if not all(torch.isfinite(torch.tensor(losses))):
        raise RuntimeError("Non-finite smoke loss")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    import json

    stats_path = output_dir / "robotwin_stats.json"
    stats_path.write_text(
        json.dumps(
            {
                "robotwin2": {
                    "action": {"min": [-1.0] * ACTION_DIM, "max": [1.0] * ACTION_DIM},
                    "state": {"min": [-1.0] * STATE_DIM, "max": [1.0] * STATE_DIM},
                }
            }
        )
    )
    config.dataset.norm_stats_path = str(stats_path)
    checkpoint_path = output_dir / "smoke.pt"
    save_v2_checkpoint(checkpoint_path, policy, config, metadata={"smoke": True, "steps": args.steps})
    restored, payload = load_v2_checkpoint(checkpoint_path, backbone=backbone, device=device)
    restored.eval()
    policy.eval()
    with torch.inference_mode():
        expected = policy(**batch)["action"]
        actual = restored(**batch)["action"]
    if not torch.allclose(actual, expected, atol=1e-5, rtol=1e-5):
        raise RuntimeError("Checkpoint roundtrip changed policy outputs")

    action_params = sum(p.numel() for p in policy.action_head.parameters())
    fusion_params = sum(p.numel() for p in policy.fusion.parameters())
    print(
        f"OK steps={args.steps} batch={args.batch_size} device={device} "
        f"loss_first={losses[0]:.5f} loss_last={losses[-1]:.5f} "
        f"action_head_params={action_params} fusion_params={fusion_params} "
        f"elapsed_per_step={elapsed / max(args.steps, 1):.2f}s checkpoint={checkpoint_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
