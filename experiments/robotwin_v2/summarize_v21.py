"""Aggregate V2.1 detailed per-task evaluation into overall/split summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

VARIANTS = ("full_v2", "no_jepa", "no_next_action", "no_language", "frozen_backbones")
SPLITS = ("val", "blind")


def _event_f1(counts: dict[str, float]) -> dict[str, Any]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall = tp / (tp + fn) if tp + fn > 0 else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched_events": int(counts.get("matched", 0)),
        "mean_abs_timing_error": (
            counts.get("timing_abs", 0.0) / counts["matched"]
            if counts.get("matched", 0) > 0
            else None
        ),
    }


def _combine_events(by_task: dict[str, Any]) -> dict[str, Any]:
    output = {}
    names = ("left", "right", "overall")
    for name in names:
        totals = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "matched": 0.0, "timing_abs": 0.0}
        for task in by_task.values():
            event = (task.get("gripper_events") or {}).get(name) or {}
            for key in ("tp", "fp", "fn"):
                totals[key] += float(event.get(key, 0) or 0)
            matched = float(event.get("matched_events", 0) or 0)
            totals["matched"] += matched
            totals["timing_abs"] += float(event.get("mean_abs_timing_error") or 0.0) * matched
        output[name] = _event_f1(totals)
    return output


def summarize_variant(detailed: dict[str, Any], variant: str) -> dict[str, Any]:
    result: dict[str, Any] = {"variant": variant, "splits": {}}
    for split in SPLITS:
        if split not in detailed.get("splits", {}):
            continue
        by_task = detailed["splits"][split]["by_task"]
        frames_total = sum(int(task["frames"]) for task in by_task.values())
        episodes_total = sum(int(task["episodes"]) for task in by_task.values())
        metric_names = sorted(
            set().union(*(set(task["metrics"].keys()) for task in by_task.values()))
        )
        metrics: dict[str, Any] = {}
        for name in metric_names:
            frame_weighted = sum(
                float(task["metrics"][name]["frame_weighted"]) * int(task["frames"])
                for task in by_task.values()
                if task["metrics"][name]["frame_weighted"] is not None
            ) / max(1, frames_total)
            task_values = [
                task["metrics"][name]["frame_weighted"]
                for task in by_task.values()
                if task["metrics"][name]["frame_weighted"] is not None
            ]
            episode_weighted = sum(
                float(task["metrics"][name]["episode_equal"]) * int(task["episodes"])
                for task in by_task.values()
                if task["metrics"][name]["episode_equal"] is not None
            ) / max(1, episodes_total)
            metrics[name] = {
                "frame_weighted": frame_weighted,
                "task_equal": sum(task_values) / max(1, len(task_values)),
                "episode_equal": episode_weighted,
            }
        result["splits"][split] = {
            "frames": frames_total,
            "episodes": episodes_total,
            "tasks": list(by_task),
            "metrics": metrics,
            "gripper_events": _combine_events(by_task),
            "by_task": by_task,
        }
    return result


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir", default="experiments/robotwin_v2/results/mini_ablations/v21/detailed"
    )
    parser.add_argument(
        "--output_dir", default="experiments/robotwin_v2/results/mini_ablations/v21"
    )
    parser.add_argument(
        "--variants", nargs="+", default=list(VARIANTS),
        help="Variant names to read from input_dir (default: P0 five-variant list).",
    )
    parser.add_argument(
        "--title", default="V2.1 P0 detailed evaluation summary",
        help="Heading line for the generated detailed_table.md.",
    )
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"variants": {}}
    for variant in args.variants:
        path = input_dir / f"{variant}.json"
        if not path.exists():
            print(f"[warn] missing {path}", flush=True)
            continue
        payload["variants"][variant] = summarize_variant(
            json.loads(path.read_text(encoding="utf-8")), variant
        )
    (output_dir / "detailed_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    lines: list[str] = [
        f"# {args.title}",
        "",
        "All numbers are offline demonstration-prediction metrics; not closed-loop success.",
        "",
    ]
    for split in SPLITS:
        lines.append(f"## {split}")
        lines.append("")
        lines.append(
            "| Variant | Action L1 frame | Action L1 task-eq | Action L1 episode-eq | Raw MAE frame | Exec16 L1 | Exec16 raw | Prefix1 L1 | Prefix4 L1 | Prefix8 L1 | Prefix16 L1 | Prefix32 L1 |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for variant, data in payload["variants"].items():
            split_data = data["splits"].get(split)
            if not split_data:
                continue
            m = split_data["metrics"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        variant,
                        _fmt(m["l1"]["frame_weighted"]),
                        _fmt(m["l1"]["task_equal"]),
                        _fmt(m["l1"]["episode_equal"]),
                        _fmt(m["raw"]["frame_weighted"]),
                        _fmt(m["prefix_16_l1"]["frame_weighted"]),
                        _fmt(m["raw16"]["frame_weighted"]),
                        _fmt(m["prefix_1_l1"]["frame_weighted"]),
                        _fmt(m["prefix_4_l1"]["frame_weighted"]),
                        _fmt(m["prefix_8_l1"]["frame_weighted"]),
                        _fmt(m["prefix_16_l1"]["frame_weighted"]),
                        _fmt(m["prefix_32_l1"]["frame_weighted"]),
                    ]
                )
                + " |"
            )
        lines.append("")
        lines.append(
            "| Variant | Arm left MAE | Arm right MAE | Gripper MAE | Exec16 arm left | Exec16 arm right | Exec16 gripper | Gripper event F1 | Precision | Recall | Timing MAE (steps) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for variant, data in payload["variants"].items():
            split_data = data["splits"].get(split)
            if not split_data:
                continue
            m = split_data["metrics"]
            e = split_data["gripper_events"]["overall"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        variant,
                        _fmt(m["arm_left"]["frame_weighted"]),
                        _fmt(m["arm_right"]["frame_weighted"]),
                        _fmt(m["gripper"]["frame_weighted"]),
                        _fmt(m["arm_left16"]["frame_weighted"]),
                        _fmt(m["arm_right16"]["frame_weighted"]),
                        _fmt(m["gripper16"]["frame_weighted"]),
                        _fmt(e["f1"]),
                        _fmt(e["precision"]),
                        _fmt(e["recall"]),
                        _fmt(e["mean_abs_timing_error"]),
                    ]
                )
                + " |"
            )
        lines.append("")
    (output_dir / "detailed_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_dir / 'detailed_summary.json'} and detailed_table.md")


if __name__ == "__main__":
    main()
