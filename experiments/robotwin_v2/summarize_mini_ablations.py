"""Summarize and evaluate the Roll-JEPA V2 mini-benchmark ablation suite.

Training-time ``metrics.jsonl`` provides the per-epoch validation curve; this
script also reloads each variant's ``best.pt`` and runs the standalone offline
evaluator on the held-out validation split (and optionally the blind split).
It writes a JSON summary and a Markdown table.  All numbers are offline
next-action / action-chunk / latent metrics, never closed-loop success rates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .eval_v2 import evaluate_checkpoint

DEFAULT_VARIANTS = (
    "full_v2",
    "no_jepa",
    "no_next_action",
    "no_language",
    "frozen_backbones",
)
VARIANT_LABELS = {
    "full_v2": "Full V2",
    "no_jepa": "w/o JEPA",
    "no_next_action": "w/o next-action",
    "no_language": "w/o language/plan",
    "frozen_backbones": "Frozen SigLIP towers",
}


def _compact_history(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        val = raw.get("val") or {}
        next_metrics = val.get("next_action") or {}
        jepa = val.get("jepa") or {}
        entries.append(
            {
                "epoch": raw.get("epoch"),
                "stage": raw.get("stage"),
                "global_step": raw.get("global_step"),
                "optimizer_steps": raw.get("optimizer_steps"),
                "train_loss": raw.get("train_loss"),
                "train_components": raw.get("train_components"),
                "val_action_normalized_weighted_l1": val.get(
                    "action_normalized_weighted_l1"
                ),
                "val_action_raw_mae": val.get("action_raw_mae"),
                "val_next_action_l1": next_metrics.get("normalized_weighted_l1"),
                "val_jepa_mse": jepa.get("mse"),
                "val_jepa_cosine": jepa.get("cosine"),
                "val_gripper_accuracy": val.get("gripper_accuracy"),
                "epoch_seconds": raw.get("epoch_seconds"),
                "elapsed_seconds": raw.get("elapsed_seconds"),
            }
        )
    return entries


def _compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    next_metrics = metrics.get("next_action") or {}
    jepa = metrics.get("jepa") or {}
    return {
        "frames": metrics.get("frames"),
        "valid_action_steps": metrics.get("valid_action_steps"),
        "action_normalized_weighted_l1": metrics.get("action_normalized_weighted_l1"),
        "action_normalized_l1": metrics.get("action_normalized_l1"),
        "action_raw_mae": metrics.get("action_raw_mae"),
        "action_arm_mae": metrics.get("action_arm_mae"),
        "action_gripper_mae": metrics.get("action_gripper_mae"),
        "gripper_accuracy": metrics.get("gripper_accuracy"),
        "pred_action_std": metrics.get("pred_action_std"),
        "target_action_std": metrics.get("target_action_std"),
        "next_action_l1": next_metrics.get("normalized_weighted_l1"),
        "next_action_raw_mae": next_metrics.get("raw_mae"),
        "jepa_mse": jepa.get("mse"),
        "jepa_cosine": jepa.get("cosine"),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def summarize(
    variants: tuple[str, ...] | list[str],
    *,
    save_dir: Path,
    output_dir: Path,
    splits: tuple[str, ...] = ("val", "blind"),
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    max_batches: int = 0,
    history_only: bool = False,
    eval_batch_size: int = 8,
    eval_num_workers: int = 4,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for variant in variants:
        run_dir = save_dir / variant
        best_checkpoint = run_dir / "best.pt"
        record: dict[str, Any] = {
            "variant": variant,
            "label": VARIANT_LABELS.get(variant, variant),
            "run_dir": str(run_dir.resolve()),
            "checkpoint": str(best_checkpoint.resolve()),
            "history": _compact_history(run_dir / "metrics.jsonl"),
        }
        best_history = [
            entry
            for entry in record["history"]
            if entry.get("val_action_normalized_weighted_l1") is not None
        ]
        if best_history:
            best_entry = min(
                best_history,
                key=lambda entry: entry["val_action_normalized_weighted_l1"],
            )
            record["best_epoch_from_log"] = best_entry["epoch"]
            record["best_val_action_l1_from_log"] = best_entry[
                "val_action_normalized_weighted_l1"
            ]
        if not best_checkpoint.exists():
            record["error"] = f"missing {best_checkpoint}"
            records.append(record)
            print(f"[warn] {variant}: missing {best_checkpoint}", flush=True)
            continue
        if history_only:
            records.append(record)
            continue
        for split in splits:
            print(f"[eval] {variant} split={split}", flush=True)
            per_path = output_dir / f"{variant}_{split}.json"
            try:
                if reuse_existing and per_path.exists():
                    print(f"[reuse] {per_path}", flush=True)
                    result = json.loads(per_path.read_text(encoding="utf-8"))
                else:
                    result = evaluate_checkpoint(
                        best_checkpoint,
                        split=split,
                        device=device,
                        max_batches=max_batches,
                        batch_size=eval_batch_size,
                        num_workers=eval_num_workers,
                    )
                    per_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            except Exception as error:  # noqa: BLE001 - report partial suite clearly
                record[f"{split}_error"] = f"{type(error).__name__}: {error}"
                print(f"[warn] {variant} {split} failed: {error}", flush=True)
                continue
            compact = _compact_metrics(result["metrics"])
            record[split] = compact
            record[f"{split}_by_task"] = {
                task: _compact_metrics(metrics)
                for task, metrics in result["by_task"].items()
            }
            record.setdefault("trainable_params", result.get("checkpoint_metadata", {}).get("trainable_params"))
            record.setdefault(
                "checkpoint_epoch", result.get("checkpoint_epoch")
            )
        records.append(record)

    payload = {
        "date": "2027-01-01",
        "scope": (
            "Mini-benchmark on 3 train tasks / 1 held-out validation task / 3 blind tasks; "
            "offline demonstration prediction metrics only, no RoboTwin closed-loop success."
        ),
        "selection_metric": "val_action_normalized_weighted_l1 (lower is better)",
        "variants": records,
    }
    (output_dir / "suite.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    lines: list[str] = []
    lines.append("# Roll-JEPA V2 mini-benchmark ablation table")
    lines.append("")
    lines.append(
        "All metrics are offline next-action/action-chunk/JEPA prediction metrics on real "
        "RoboTwin demonstrations. They are not closed-loop task success rates."
    )
    lines.append("")
    lines.append("| Variant | Best epoch | Val action L1 ↓ | Val raw MAE ↓ | Val next-action L1 ↓ | Val JEPA MSE ↓ | Val JEPA cos ↑ | Blind action L1 ↓ | Blind raw MAE ↓ | Blind next-action L1 ↓ | Blind JEPA MSE ↓ |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for record in records:
        val = record.get("val") or {}
        blind = record.get("blind") or {}
        lines.append(
            "| {label} | {epoch} | {val_l1} | {val_mae} | {val_next} | {val_jepa} | {val_cos} | {blind_l1} | {blind_mae} | {blind_next} | {blind_jepa} |".format(
                label=record["label"],
                epoch=record.get("best_epoch_from_log", "-"),
                val_l1=_fmt(val.get("action_normalized_weighted_l1")),
                val_mae=_fmt(val.get("action_raw_mae")),
                val_next=_fmt(val.get("next_action_l1")),
                val_jepa=_fmt(val.get("jepa_mse")),
                val_cos=_fmt(val.get("jepa_cosine")),
                blind_l1=_fmt(blind.get("action_normalized_weighted_l1")),
                blind_mae=_fmt(blind.get("action_raw_mae")),
                blind_next=_fmt(blind.get("next_action_l1")),
                blind_jepa=_fmt(blind.get("jepa_mse")),
            )
        )
    lines.append("")
    lines.append("## Validation curve (action L1)")
    lines.append("")
    epochs = sorted(
        {
            entry["epoch"]
            for record in records
            for entry in record.get("history", [])
            if entry.get("epoch") is not None
        }
    )
    lines.append("| Variant | " + " | ".join(f"Epoch {epoch}" for epoch in epochs) + " |")
    lines.append("| --- | " + " | ".join("---:" for _ in epochs) + " |")
    for record in records:
        by_epoch = {entry["epoch"]: entry for entry in record.get("history", [])}
        values = [
            _fmt(by_epoch.get(epoch, {}).get("val_action_normalized_weighted_l1"))
            for epoch in epochs
        ]
        lines.append(f"| {record['label']} | " + " | ".join(values) + " |")
    lines.append("")
    lines.append("## Blind per-task action L1 / raw MAE")
    lines.append("")
    blind_tasks: list[str] = []
    for record in records:
        for task in (record.get("blind_by_task") or {}):
            if task not in blind_tasks:
                blind_tasks.append(task)
    if blind_tasks:
        lines.append("| Variant | Task | Action L1 ↓ | Raw MAE ↓ | Next-action L1 ↓ | JEPA MSE ↓ |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
        for record in records:
            for task in blind_tasks:
                metrics = (record.get("blind_by_task") or {}).get(task)
                if metrics is None:
                    continue
                lines.append(
                    f"| {record['label']} | {task} | "
                    f"{_fmt(metrics.get('action_normalized_weighted_l1'))} | "
                    f"{_fmt(metrics.get('action_raw_mae'))} | "
                    f"{_fmt(metrics.get('next_action_l1'))} | "
                    f"{_fmt(metrics.get('jepa_mse'))} |"
                )
    else:
        lines.append("Blind evaluation was not available for these runs.")
    lines.append("")
    lines.append(
        "Variant meanings: `w/o JEPA` sets the JEPA lambda to 0 and skips the dynamics head; "
        "`w/o next-action` sets the next-action lambda to 0 and skips that head; "
        "`w/o language/plan` bypasses the SigLIP text tower and structured fields; "
        "`Frozen SigLIP towers` keeps vision and text frozen for all three stages."
    )
    (output_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_dir / 'suite.json'} and {output_dir / 'table.md'}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--save_dir", default="checkpoints/robotwin_v2/mini_ablations")
    parser.add_argument("--output_dir", default="experiments/robotwin_v2/results/mini_ablations")
    parser.add_argument("--splits", nargs="+", default=["val", "blind"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_batches", type=int, default=0)
    parser.add_argument("--history-only", action="store_true")
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--eval_num_workers", type=int, default=4)
    parser.add_argument("--reuse_existing", action="store_true")
    args = parser.parse_args()
    summarize(
        args.variants,
        save_dir=Path(args.save_dir),
        output_dir=Path(args.output_dir),
        splits=tuple(args.splits),
        device=args.device,
        max_batches=args.max_batches,
        history_only=args.history_only,
        eval_batch_size=args.eval_batch_size,
        eval_num_workers=args.eval_num_workers,
        reuse_existing=args.reuse_existing,
    )


if __name__ == "__main__":
    main()
