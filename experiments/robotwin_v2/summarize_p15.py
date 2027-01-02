"""Generate V2.1 P1.5 tables (training, causal evaluation, baselines, self-history)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

CAUSAL_VARIANTS = [
    "B0_causal_no_language",
    "B1_causal_qpos_no_language",
    "B2_causal_relarm_no_language",
    "B3_causal_split_no_language",
    "B4_causal_event_no_language",
]
ANCHORS = [
    "full_v2",
    "no_language",
    "full_v2_prev_action",
    "full_v2_prev_action_no_language",
    "full_v2_prev_action_qpos",
    "full_v2_prev_action_no_language_qpos",
]
SPLITS = ("val", "blind")


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def pct(new: float | None, old: float | None) -> str:
    if new is None or old is None or old == 0:
        return "-"
    return f"{100.0 * (new - old) / old:+.1f}%"


def metric(summary: dict[str, Any], split: str, name: str, mode: str = "frame_weighted") -> float | None:
    try:
        return summary["splits"][split]["metrics"][name][mode]
    except KeyError:
        return None


def event_f1(summary: dict[str, Any], split: str) -> dict[str, Any] | None:
    try:
        return summary["splits"][split]["gripper_events"]["overall"]
    except KeyError:
        return None


def training_table(p15_dir: Path, metrics_dir: Path) -> list[str]:
    lines = [
        "| Run | State / 动作表示 / 夹爪 / 事件 | 3-epoch 训练计算时间 | 最佳 epoch | 最佳 val L1 | 最后 val L1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    desc = {
        "B0_causal_no_language": "16D A1 history / absolute / shared w=0.2 / 无",
        "B1_causal_qpos_no_language": "30D A2 history+qpos / absolute / shared w=0.2 / 无",
        "B2_causal_relarm_no_language": "30D / relative arm（共享头） / shared w=0.2 / 无",
        "B3_causal_split_no_language": "30D / relative arm / 独立 32×2 头（λ_g=1） / 无",
        "B4_causal_event_no_language": "30D / relative arm / 独立 32×2 头（λ_g=1） / 事件 BCE λ_e=0.5",
    }
    for run in CAUSAL_VARIANTS:
        path = metrics_dir / f"{run}.jsonl"
        if not path.exists():
            lines.append(f"| {run} | {desc[run]} | - | - | - | - |")
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        vals = [
            (float((row.get("val") or {}).get("action_normalized_weighted_l1", float("nan"))), row)
            for row in rows
        ]
        best_val, best_row = min(vals, key=lambda item: item[0])
        # Sum per-epoch wall time so stage-boundary resumes (separate process,
        # elapsed_seconds reset) still report the total training cost.
        elapsed = sum(float(row.get("epoch_seconds", 0.0)) for row in rows)
        lines.append(
            f"| {run} | {desc[run]} | {elapsed / 60.0:.1f} min | "
            f"{best_row['stage']}/e{best_row['epoch']} | {best_val:.5f} | {vals[-1][0]:.5f} |"
        )
    return lines


def build_tables(p15_dir: Path, old_summary_path: Path, metrics_dir: Path, selfhistory_paths: list[Path]) -> str:
    causal = json.loads((p15_dir / "detailed_summary.json").read_text(encoding="utf-8"))["variants"]
    old = json.loads(old_summary_path.read_text(encoding="utf-8"))["variants"] if old_summary_path.exists() else {}
    lines: list[str] = []
    lines.append("### T1. B0–B4 训练概况（同 3 epochs、seed 8、no_language、raw causal）")
    lines.append("")
    lines += training_table(p15_dir, metrics_dir)
    lines.append("")

    for split, title in (("val", "Val（turn_switch）"), ("blind", "Blind（3 tasks）")):
        lines.append(f"### T2-{split}. {title}：因果协议下 B0–B4 离线指标（frame-weighted）")
        lines.append("")
        lines.append(
            "| Variant | Exec16 L1 | Active-motion L1 | Delta Action L1 | Prefix1 L1 | Full32 L1 | raw16 MAE | Gripper16 MAE | Event F1 (P/R) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for run in CAUSAL_VARIANTS:
            s = causal.get(run)
            if not s or split not in s["splits"]:
                lines.append(f"| {run} | - | - | - | - | - | - | - | - |")
                continue
            e = event_f1(s, split) or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        run,
                        fmt(metric(s, split, "prefix_16_l1")),
                        fmt(metric(s, split, "active16_l1")),
                        fmt(metric(s, split, "delta16_l1")),
                        fmt(metric(s, split, "prefix_1_l1")),
                        fmt(metric(s, split, "l1")),
                        fmt(metric(s, split, "raw16")),
                        fmt(metric(s, split, "gripper16")),
                        f"{fmt(e.get('f1'))} ({fmt(e.get('precision'), 3)}/{fmt(e.get('recall'), 3)})",
                    ]
                )
                + " |"
            )
        lines.append("")
        lines.append(f"### T2b-{split}. 任务均衡（task-equal）与分任务 Exec16")
        lines.append("")
        lines.append("| Variant | Exec16 task-eq | Active task-eq | Delta task-eq | " + " | ".join(
            sorted({task for run in CAUSAL_VARIANTS if run in causal for task in causal[run]["splits"].get(split, {}).get("by_task", {})})
        ) + " |")
        task_names = sorted({task for run in CAUSAL_VARIANTS if run in causal for task in causal[run]["splits"].get(split, {}).get("by_task", {})})
        lines.append("| --- | ---: | ---: | ---: | " + " | ".join(["---:"] * len(task_names)) + " |")
        for run in CAUSAL_VARIANTS:
            s = causal.get(run)
            if not s or split not in s["splits"]:
                lines.append(f"| {run} | - | - | - | " + " | ".join(["-"] * len(task_names)) + " |")
                continue
            tasks = s["splits"][split]["by_task"]
            per_task = [fmt(tasks[t]["metrics"]["prefix_16_l1"]["frame_weighted"]) if t in tasks else "-" for t in task_names]
            lines.append(
                "| "
                + " | ".join(
                    [
                        run,
                        fmt(metric(s, split, "prefix_16_l1", "task_equal")),
                        fmt(metric(s, split, "active16_l1", "task_equal")),
                        fmt(metric(s, split, "delta16_l1", "task_equal")),
                    ]
                    + per_task
                )
                + " |"
            )
        lines.append("")

    lines.append("### T3. 旧协议（legacy retained）历史锚点（Exec16 / Prefix1 / Event F1）")
    lines.append("")
    lines.append("| Variant | Val Exec16 | Val Prefix1 | Val Event F1 | Blind Exec16 | Blind Task-eq Exec16 | Blind Prefix1 | Blind Event F1 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in ANCHORS:
        s = old.get(name)
        if not s:
            lines.append(f"| {name} | - | - | - | - | - | - | - |")
            continue
        ev = lambda split: (event_f1(s, split) or {}).get("f1")
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    fmt(metric(s, "val", "prefix_16_l1")),
                    fmt(metric(s, "val", "prefix_1_l1")),
                    fmt(ev("val")),
                    fmt(metric(s, "blind", "prefix_16_l1")),
                    fmt(metric(s, "blind", "prefix_16_l1", "task_equal")),
                    fmt(metric(s, "blind", "prefix_1_l1")),
                    fmt(ev("blind")),
                ]
            )
            + " |"
        )
    lines.append("")
    lines.append("*旧协议锚点仅供历史参考：其 target 首步已执行、history 晚一步，不能与 T2 因果协议数值直接比较；旧 detailed 未计算 Active/Delta。*")
    lines.append("")

    # Self-history tables
    sh_any = False
    for sh_path in selfhistory_paths:
        if not sh_path.exists():
            continue
        sh = json.loads(sh_path.read_text(encoding="utf-8"))
        for variant, payload in sh.get("variants", {}).items():
            if "splits" not in payload:
                continue
            sh_any = True
            lines.append(f"### T4. 自身历史分块 rollout：`{variant}`（16 步执行块；离线示范观测，非闭环）")
            lines.append("")
            lines.append("| Split | Mode | blocks | Exec16 L1 | First-step L1 | Full32 L1 | Arm MAE16 | Gripper MAE16 |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for split in SPLITS:
                split_data = payload.get("splits", {}).get(split)
                if not split_data:
                    continue
                for mode in ("teacher_history", "self_history"):
                    m = split_data["modes"].get(mode, {})
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                split,
                                mode,
                                str(m.get("blocks", "-")),
                                fmt(m.get("exec16_l1")),
                                fmt(m.get("first_step_l1")),
                                fmt(m.get("full32_l1")),
                                fmt(m.get("arm_mae_16")),
                                fmt(m.get("gripper_mae_16")),
                            ]
                        )
                        + " |"
                    )
            lines.append("")
            lines.append("**整段 episode 拼接后的夹爪事件 F1**（每块只取执行的前 16 步、按块顺序拼接；阈值 0.5、±1 步贪心匹配；causal 协议前置初始命令 a_0）：")
            lines.append("")
            lines.append("| Split | Mode | Stitched steps | Target events | Pred events | Precision | Recall | F1 | Macro F1 (L/R) | Episodes with target/pred |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |")
            for split in SPLITS:
                split_data = payload.get("splits", {}).get(split)
                if not split_data:
                    continue
                for mode in ("teacher_history", "self_history"):
                    m = split_data["modes"].get(mode, {})
                    st = m.get("event_f1_stitched") or {}
                    overall = st.get("overall") or {}
                    macro = st.get("episode_macro_f1") or {}
                    lines.append(
                        "| "
                        + " | ".join(
                            [
                                split,
                                mode,
                                str(st.get("stitched_steps", "-")),
                                str(
                                    int(overall.get("tp", 0)) + int(overall.get("fn", 0))
                                ),
                                str(
                                    int(overall.get("tp", 0)) + int(overall.get("fp", 0))
                                ),
                                fmt(overall.get("precision")),
                                fmt(overall.get("recall")),
                                fmt(overall.get("f1")),
                                f"{fmt(macro.get('left'))}/{fmt(macro.get('right'))}",
                                f"{st.get('episodes_with_target_events', '-')}/{st.get('episodes_with_predicted_events', '-')}",
                            ]
                        )
                        + " |"
                    )
            lines.append("")
            lines.append("按 block 的 Exec16 L1（teacher vs self；blocks 从 0 起）：")
            lines.append("")
            for split in SPLITS:
                split_data = payload.get("splits", {}).get(split)
                if not split_data:
                    continue
                teacher = split_data["modes"]["teacher_history"].get("by_block", {})
                self_ = split_data["modes"]["self_history"].get("by_block", {})
                blocks = sorted(set(teacher) & set(self_), key=int)
                lines.append(f"- **{split}**：" + "；".join(
                    f"b{b}: {fmt(teacher[b].get('exec16_l1'))}→{fmt(self_[b].get('exec16_l1'))}" for b in blocks
                ))
            lines.append("")
            lines.append(f"- protocol: `{json.dumps(payload.get('protocol', {}), ensure_ascii=False)}`")
            lines.append(f"- first_block_equal: " + ", ".join(
                f"{split}={split_data.get('first_block_equal')}" for split, split_data in payload.get("splits", {}).items()
            ))
            lines.append("")
    if not sh_any:
        lines.append("### T4. 自身历史分块 rollout")
        lines.append("")
        lines.append("*尚未生成 self-history 结果。*")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p15_dir", default="experiments/robotwin_v2/results/mini_ablations/v21/p15")
    parser.add_argument(
        "--old_summary",
        default="experiments/robotwin_v2/results/mini_ablations/v21/p1/qpos/detailed_summary.json",
    )
    parser.add_argument("--metrics_dir", default="experiments/robotwin_v2/results/mini_ablations/training_metrics")
    parser.add_argument(
        "--selfhistory",
        nargs="*",
        default=[
            "experiments/robotwin_v2/results/mini_ablations/v21/p15/self_history_rollout_A1.json",
            "experiments/robotwin_v2/results/mini_ablations/v21/p15/self_history_rollout_B0_B2.json",
            "experiments/robotwin_v2/results/mini_ablations/v21/p15/self_history_rollout_B3.json",
            "experiments/robotwin_v2/results/mini_ablations/v21/p15/self_history_rollout_B4.json",
            "experiments/robotwin_v2/results/mini_ablations/v21/p15/self_history_rollout_causal.json",
        ],
    )
    args = parser.parse_args()
    p15 = Path(args.p15_dir)
    text = build_tables(
        p15,
        Path(args.old_summary),
        Path(args.metrics_dir),
        [Path(p) for p in args.selfhistory],
    )
    (p15 / "tables.md").write_text(text, encoding="utf-8")
    print(f"Wrote {p15 / 'tables.md'}")


if __name__ == "__main__":
    main()
