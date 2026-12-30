"""Offline Qwen3.5-2B labeling of LIBERO task instructions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.labels import (  # noqa: E402
    task_name_to_instruction,
    write_condition_labels,
)
from experiments.qwen35_fusion.model_io import (  # noqa: E402
    file_sha256,
    inspect_checkpoint,
)
from experiments.qwen35_fusion.qwen_backend import QwenSemanticGenerator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Roll-JEPA checkpoint whose task_names should be labeled")
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B",
                        help="HF model id or local Qwen3.5-2B directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--task_name", action="append", default=[],
                        help="Label only these exact task names (repeatable)")
    parser.add_argument("--instruction", default=None,
                        help="Override instruction; only valid with one selected task")
    parser.add_argument("--max_tasks", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=160)
    parser.add_argument("--max_steps", type=int, default=4)
    parser.add_argument("--image", default=None,
                        help="Optional scene image shown to Qwen for every task")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()

    checkpoint = inspect_checkpoint(args.checkpoint)
    all_names = list(checkpoint["task_names"])
    if args.task_name:
        unknown = [name for name in args.task_name if name not in all_names]
        if unknown:
            raise SystemExit(f"Unknown task names: {unknown}")
        selected = list(dict.fromkeys(args.task_name))
    else:
        selected = all_names
    if args.max_tasks > 0:
        selected = selected[: args.max_tasks]
    if not selected:
        raise SystemExit("No tasks selected")
    if args.instruction is not None and len(selected) != 1:
        raise SystemExit("--instruction requires exactly one selected task")

    image = None
    if args.image:
        from PIL import Image
        image = Image.open(args.image).convert("RGB")
        print(f"scene image: {args.image} size={image.size}", flush=True)

    print(
        f"Loading {args.model} on {args.device or 'auto'} ({args.dtype}); "
        f"labeling {len(selected)} task(s)",
        flush=True,
    )
    generator = QwenSemanticGenerator(
        args.model,
        device=args.device,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        max_steps=args.max_steps,
        local_files_only=args.local_files_only,
    )
    labels = {}
    instructions = {}
    raw_outputs = {}
    latencies_ms = {}
    failures: dict[str, str] = {}
    for index, task_name in enumerate(selected, 1):
        instruction = (
            args.instruction if args.instruction is not None
            else task_name_to_instruction(task_name)
        )
        instructions[task_name] = instruction
        try:
            result = generator.generate(instruction, image=image)
        except Exception as error:  # noqa: BLE001 - report failures after the loop
            failures[task_name] = f"{type(error).__name__}: {error}"
            print(f"[{index}/{len(selected)}] FAILED {task_name}: {failures[task_name]}",
                  flush=True)
            continue
        labels[task_name] = result.condition
        raw_outputs[task_name] = result.raw_output
        latencies_ms[task_name] = result.latency_ms
        print(
            f"[{index}/{len(selected)}] {task_name} "
            f"latency={result.latency_ms:.1f}ms tokens={result.generated_tokens} "
            f"steps={len(result.condition.steps)}",
            flush=True,
        )
        print("  " + json.dumps(result.condition.to_dict(), ensure_ascii=False), flush=True)
    if failures:
        print("\nLabeling failed for:", flush=True)
        for task_name, error in failures.items():
            print(f"- {task_name}: {error}", flush=True)
        raise SystemExit("No label file written because at least one task failed")

    generator_meta = {
        "model_id": args.model,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "image": args.image,
        "max_new_tokens": args.max_new_tokens,
        "max_steps": args.max_steps,
    }
    output = write_condition_labels(
        args.output,
        labels,
        instructions=instructions,
        raw_outputs=raw_outputs,
        latencies_ms=latencies_ms,
        generator=generator_meta,
    )
    mean_latency = sum(latencies_ms.values()) / len(latencies_ms)
    print(
        f"Wrote {output} ({len(labels)} labels, mean latency {mean_latency:.1f} ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
