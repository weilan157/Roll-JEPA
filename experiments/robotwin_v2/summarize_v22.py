"""Generate V2.2 P0 tables from rollout / gripper / visual diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

VARIANTS = ["B2_causal_relarm_no_language", "B3_causal_split_no_language"]
SPLITS = ["val", "blind"]


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def pct(new: Any, old: Any, digits: int = 1) -> str:
    if new is None or old is None or old == 0:
        return "-"
    return f"{100.0 * (float(new) - float(old)) / float(old):+.{digits}f}%"


def build(base: Path) -> str:
    rollout = json.loads((base / "rollout_diagnostics.json").read_text(encoding="utf-8"))
    gripper_path = base / "gripper_trajectory_diagnostics.json"
    gripper = json.loads(gripper_path.read_text(encoding="utf-8")) if gripper_path.exists() else {"runs": {}}
    visual_path = base / "visual_counterfactual.json"
    visual = json.loads(visual_path.read_text(encoding="utf-8")) if visual_path.exists() else None
    lines: list[str] = []

    lines.append("### T1. P0.4 重规划频率对照（self_history；H=16/8/4，预测长度 32，只执行前 H 步）")
    lines.append("")
    lines.append("| Variant | Split | H | ExecAll L1 | ExecH L1 | First-step | Active L1 | Delta L1 | Grip MAE | Event F1@1 | Event F1@8 | Boundary jump | Within jump | Decisions/ep | ms/sample |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for variant in VARIANTS:
        if variant not in rollout.get("variants", {}):
            continue
        for split in SPLITS:
            runs = rollout["variants"][variant]["splits"].get(split, {}).get("runs", {})
            for h in (16, 8, 4):
                run = runs.get(f"self_history_H{h}")
                if not run:
                    continue
                m = run["metrics"]["frame_weighted"]
                ev1 = run["gripper_events"]["1"]["overall"]["f1"]
                ev8 = run["gripper_events"]["8"]["overall"]["f1"]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            variant[:2],
                            split,
                            str(h),
                            fmt(m.get("exec_all_l1")),
                            fmt(m.get("exec_h_l1")),
                            fmt(m.get("first_step_l1")),
                            fmt(m.get("active_all_l1")),
                            fmt(m.get("delta_all_l1")),
                            fmt(m.get("gripper_mae_all")),
                            fmt(ev1),
                            fmt(ev8),
                            fmt(run["smoothness"].get("pred_boundary_jump")),
                            fmt(run["smoothness"].get("pred_within_jump")),
                            f"{run['decisions'] / max(1, run['episodes']):.1f}",
                            fmt(run.get("policy_ms_per_sample"), 2),
                        ]
                    )
                    + " |"
                )
    lines.append("")
    lines.append("*Boundary/within jump = weighted L1 between consecutive raw predicted commands (normalized units); boundary jumps are at new chunk starts. ms/sample is offline batched GPU model forward (batch 8), not end-to-end robot latency. Decisions/ep counts per-episode decisions (one per executed block).*")
    lines.append("")

    lines.append("### T2. P0.3 Self-Command 一致性对照（H=16；Teacher / Self-History / Self-Command）")
    lines.append("")
    lines.append("| Variant | Split | Mode | ExecAll L1 | First-step | Active L1 | Delta L1 | Grip MAE | Event F1@1 | Event F1@8 |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for variant in VARIANTS:
        if variant not in rollout.get("variants", {}):
            continue
        for split in SPLITS:
            runs = rollout["variants"][variant]["splits"].get(split, {}).get("runs", {})
            for mode, label in (("teacher_history", "Teacher"), ("self_history", "Self-History"), ("self_command", "Self-Command")):
                run = runs.get(f"{mode}_H16")
                if not run:
                    continue
                m = run["metrics"]["frame_weighted"]
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            variant[:2], split, label,
                            fmt(m.get("exec_all_l1")), fmt(m.get("first_step_l1")),
                            fmt(m.get("active_all_l1")), fmt(m.get("delta_all_l1")),
                            fmt(m.get("gripper_mae_all")),
                            fmt(run["gripper_events"]["1"]["overall"]["f1"]),
                            fmt(run["gripper_events"]["8"]["overall"]["f1"]),
                        ]
                    )
                    + " |"
                )
    lines.append("")

    if gripper.get("runs"):
        lines.append("### T3. P0.2 夹爪事件容差 F1（H=16；±1/2/4/8 步匹配）")
        lines.append("")
        lines.append("| Variant | Split | Mode | F1@1 | F1@2 | F1@4 | F1@8 | FP/ep | Episodes with FP | Target events | Pred events |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for variant in VARIANTS:
            for split in SPLITS:
                for mode in ("teacher_history", "self_history", "self_command"):
                    key = f"{variant}/{split}/{mode}_H16"
                    if key not in gripper["runs"]:
                        continue
                    item = gripper["runs"][key]
                    o = item["overall"]
                    f1s = [fmt(item["overall_matches_by_tolerance"][str(t)]["f1"]) for t in (1, 2, 4, 8)]
                    targs = sum(v["open"] + v["close"] for v in o["target_events"].values())
                    preds = sum(v["open"] + v["close"] for v in o["pred_events"].values())
                    lines.append(
                        f"| {variant[:2]} | {split} | {mode} | "
                        + " | ".join(f1s)
                        + f" | {fmt(o['fp_per_episode_mean'], 2)} | {o['episodes_with_false_alarm']}/{o['episodes']} | {targs} | {preds} |"
                    )
        lines.append("")
        lines.append("### T4. P0.2 夹爪轨迹诊断（H=16）")
        lines.append("")
        lines.append("| Variant | Split | Mode | First-close err mean/abs | ±8 early/exact/late | >4 early/late | Side confusion | FP boundary frac (uniform) | Pred-boundary frac | Pred intervals ≤2 / ≤4 (n) | Pred closed next4 | Reopen≤4 |")
        lines.append("| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: |")
        for variant in VARIANTS:
            for split in SPLITS:
                for mode in ("teacher_history", "self_history", "self_command"):
                    key = f"{variant}/{split}/{mode}_H16"
                    if key not in gripper["runs"]:
                        continue
                    o = gripper["runs"][key]["overall"]
                    fc = o["first_close_error"]
                    tm = o["tolerance8_timing"]
                    bf = o["false_alarm_block_offsets"]
                    iv = o["event_intervals"]
                    hold = o["post_close_hold"]
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                variant[:2], split, mode,
                                f"{fmt(fc.get('mean'), 2)}/{fmt(fc.get('abs_mean'), 2)}",
                                f"{tm['early']}/{tm['exact_within_1']}/{tm['late']}",
                                f"{tm['early_over_4']}/{tm['late_over_4']}",
                                str(o["side_confusion_events"]),
                                f"{fmt(bf['fraction'], 3)} ({fmt(bf['uniform_3_over_H'], 3)})",
                                fmt(o["predicted_event_block_offsets"]["fraction_at_boundary"], 3),
                                f"{iv['pred_le2']}/{iv['pred_le4']} ({iv['pred_n']})",
                                fmt(hold["pred_closed_fraction_next4"], 3),
                                str(hold["pred_reopen_within4_events"]),
                            ]
                        )
                        + " |"
                    )
        lines.append("")
        lines.append("**P0.2 blind self_history 分任务（H=16）**")
        lines.append("")
        lines.append("| Variant | Task | F1@1 | F1@4 | F1@8 | FP/ep | First-close mean | Boundary FP frac | Side confusion |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for variant in VARIANTS:
            key = f"{variant}/blind/self_history_H16"
            if key not in gripper["runs"]:
                continue
            for task, item in gripper["runs"][key]["by_task"].items():
                lines.append(
                    f"| {variant[:2]} | {task} | "
                    + " | ".join(fmt(item["matches_by_tolerance"][str(t)]["f1"]) for t in (1, 4, 8))
                    + f" | {fmt(item['fp_per_episode_mean'], 2)} | {fmt(item['first_close_error'].get('mean'), 2)} | {fmt(item['false_alarm_block_offsets']['fraction'], 3)} | {item['side_confusion_events']} |"
                )
        lines.append("")

    if visual is not None:
        lines.append("### T5. P0.1 视觉反事实（只替换当前 RGB；state/history/targets 固定）")
        lines.append("")
        for variant, vdata in visual.get("variants", {}).items():
            for split in SPLITS:
                if split not in vdata.get("splits", {}):
                    continue
                sdata = vdata["splits"][split]
                lines.append(f"**{variant[:2]} / {split}**（frames={sdata['frames']}；verification max_abs_diff={sdata.get('verification', {}).get('max_abs_diff')}）")
                lines.append("")
                lines.append("| Condition | Exec16 L1 | ΔExec16 | Active L1 | ΔActive | Delta L1 | Prefix1 | Full32 | Grip MAE | Arm L/R MAE | Event F1 |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
                for condition in visual["conditions"]:
                    c = sdata["conditions"].get(condition)
                    if not c:
                        continue
                    m = c["frame_weighted"]["metrics"]
                    rel = c.get("relative_to_V0", {})
                    event = c["frame_weighted"]["gripper_events"]["overall"]["f1"]
                    lines.append(
                        f"| {condition} | {fmt(m.get('exec16_l1'))} | {pct(m.get('exec16_l1'), sdata['conditions']['V0_correct']['frame_weighted']['metrics'].get('exec16_l1'))} | "
                        f"{fmt(m.get('active16_l1'))} | {pct(m.get('active16_l1'), sdata['conditions']['V0_correct']['frame_weighted']['metrics'].get('active16_l1'))} | "
                        f"{fmt(m.get('delta16_l1'))} | {fmt(m.get('prefix1_l1'))} | {fmt(m.get('full32_l1'))} | "
                        f"{fmt(m.get('gripper16_mae'))} | {fmt(m.get('arm_left16_mae'))}/{fmt(m.get('arm_right16_mae'))} | {fmt(event)} |"
                    )
                lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="experiments/robotwin_v2/results/mini_ablations/v22/p0")
    parser.add_argument("--output", default="experiments/robotwin_v2/results/mini_ablations/v22/p0/tables.md")
    args = parser.parse_args()
    base = Path(args.base)
    text = build(base)
    Path(args.output).write_text(text, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
