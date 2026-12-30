"""End-to-end wiring check: Qwen3.5-2B -> condition -> Roll-JEPA action head.

This loads the real Roll-JEPA checkpoint and interface and runs real Qwen3.5-2B
inference. Without a LIBERO scene image the wrist image is synthetic, so this is
a weight/wiring/latency smoke test, not a closed-loop success-rate evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.fusion_policy import QwenFusionPolicy  # noqa: E402
from experiments.qwen35_fusion.model_io import (  # noqa: E402
    file_sha256,
    load_base_model,
)
from experiments.qwen35_fusion.qwen_backend import QwenSemanticGenerator  # noqa: E402
from experiments.qwen35_fusion.schema import StructuredCondition  # noqa: E402
from experiments.qwen35_fusion.training import load_interface_checkpoint  # noqa: E402


def _latency_ms(fn, *, warmup: int, repeats: int, device: torch.device) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    timings = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter() - started) * 1000.0)
    timings.sort()
    n = len(timings)
    return {
        "mean_ms": sum(timings) / n,
        "p50_ms": timings[n // 2],
        "p95_ms": timings[min(n - 1, int(0.95 * n))],
        "min_ms": timings[0],
        "max_ms": timings[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config",
                        default=str(PROJECT_ROOT / "experiments/qwen35_fusion/roll_jepa_epoch45.yaml"))
    parser.add_argument("--base_checkpoint",
                        default=str(PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt"))
    parser.add_argument("--interface",
                        default=str(PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/fusion_interface.pt"))
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--instruction",
                        default="pick up the black bowl and place it on the plate")
    parser.add_argument("--image", default=None,
                        help="Optional scene image for Qwen; wrist input remains synthetic")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--max_steps", type=int, default=4)
    parser.add_argument("--local_files_only", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        f"torch={torch.__version__} cuda={torch.version.cuda} device={device} "
        f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'}",
        flush=True,
    )
    config, model, checkpoint = load_base_model(
        args.base_config, args.base_checkpoint, device=device
    )
    encoder, interface_payload = load_interface_checkpoint(args.interface)
    encoder = encoder.to(device)
    policy = QwenFusionPolicy(model, encoder).to(device).eval()
    print(
        f"Roll-JEPA epoch={checkpoint.get('epoch')} tasks={len(checkpoint['task_names'])} "
        f"embed_dim={model.embed_dim} checkpoint_sha256={file_sha256(args.base_checkpoint)[:16]}...",
        flush=True,
    )
    print(
        "interface: "
        f"{sum(p.numel() for p in encoder.parameters())} params, "
        f"object_vocab={len(encoder.object_vocab)}, "
        f"distill_cosine="
        f"{interface_payload.get('metadata', {}).get('metrics', {}).get('final_metrics', {}).get('embedding', {}).get('cosine')}",
        flush=True,
    )

    image = None
    if args.image:
        from PIL import Image
        image = Image.open(args.image).convert("RGB")
        print(f"Qwen scene image: {args.image} size={image.size}", flush=True)
    else:
        print("Qwen scene image: none (text-only slow path)", flush=True)
    generator = QwenSemanticGenerator(
        args.model,
        device=str(device),
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        max_steps=args.max_steps,
        local_files_only=args.local_files_only,
    )
    result = generator.generate(args.instruction, image=image)
    print("Qwen condition:", json.dumps(result.condition.to_dict(), ensure_ascii=False), flush=True)
    print(
        f"Qwen latency={result.latency_ms:.1f}ms prompt_tokens={result.prompt_tokens} "
        f"generated_tokens={result.generated_tokens}",
        flush=True,
    )

    # Synthetic wrist observations for the fast path; only wiring and timing.
    cameras = len(config.dataset.camera_names)
    image_size = tuple(config.dataset.image_size)
    pixel_values = torch.zeros(
        (1, cameras, 3, image_size[0], image_size[1]), dtype=torch.uint8, device=device
    )
    state = torch.zeros((1, model.state_dim), dtype=torch.float32, device=device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    conditions = [result.condition]

    def fast_forward():
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                return policy.predict_action(pixel_values, state, conditions)

    action = fast_forward()
    if not torch.isfinite(action).all():
        raise RuntimeError("Non-finite action predicted by the fusion policy")
    action_physical = policy.denormalize_action(action)

    # Seen-task parity diagnostic: feed an interface-encoded task condition and
    # the same task ID through the base policy on the same synthetic image.
    task_names = list(interface_payload["task_names"])
    parity = None
    if task_names:
        first_task = task_names[0]
        first_condition = encoder.vectorize_conditions(
            [StructuredCondition.from_dict(interface_payload["labels"][first_task])],
            device=device,
        )
        with torch.inference_mode():
            features = model.encode(pixel_values)
            condition_embedding = encoder(
                first_condition["field_ids"],
                first_condition["speed_features"],
                first_condition["step_mask"],
            )
            base_action = model.predict_action(
                features, state, task_ids=torch.tensor([0], device=device)
            )
            fused_action = model.predict_action(
                features, state, task_embedding=condition_embedding
            )
        difference = (base_action - fused_action).abs()
        parity = {
            "task": first_task,
            "base_task_id": 0,
            "max_abs_diff_normalized": float(difference.max().detach().cpu()),
            "mean_abs_diff_normalized": float(difference.mean().detach().cpu()),
        }
        print("seen-task parity:", json.dumps(parity, ensure_ascii=False), flush=True)
        del first_condition, features, condition_embedding, base_action, fused_action, difference

    latency = _latency_ms(
        fast_forward, warmup=args.warmup, repeats=args.repeats, device=device
    )
    print(
        f"fast policy: action_shape={tuple(action.shape)} "
        f"latency_mean={latency['mean_ms']:.2f}ms p95={latency['p95_ms']:.2f}ms "
        f"(encode + action head, {device})",
        flush=True,
    )
    print("first physical action:", [round(float(value), 5) for value in action_physical[0, 0].cpu()], flush=True)

    report = {
        "image_for_qwen": args.image,
        "wrist_image": "synthetic zeros (wiring smoke only)",
        "instruction": args.instruction,
        "condition": result.condition.to_dict(),
        "qwen": {
            "model": args.model,
            "latency_ms": result.latency_ms,
            "prompt_tokens": result.prompt_tokens,
            "generated_tokens": result.generated_tokens,
            "raw_output": result.raw_output,
        },
        "fast_policy": {
            "action_shape": list(action.shape),
            "latency": latency,
            "first_physical_action": [float(v) for v in action_physical[0, 0].cpu()],
        },
        "seen_task_parity": parity,
        "interface": {
            "path": str(args.interface),
            "sha256": file_sha256(args.interface),
            "metadata": interface_payload.get("metadata", {}),
        },
        "roll_jepa": {
            "checkpoint": str(args.base_checkpoint),
            "sha256": file_sha256(args.base_checkpoint),
            "epoch": checkpoint.get("epoch"),
            "task_count": len(checkpoint.get("task_names", [])),
            "embed_dim": model.embed_dim,
        },
    }
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print("wrote report:", report_path, flush=True)
    print("SMOKE TEST PASSED", flush=True)


if __name__ == "__main__":
    main()
