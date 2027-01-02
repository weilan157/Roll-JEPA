"""V2.2 same-epoch 2x2 decoupling analysis (head architecture x gripper loss).

The best-checkpoint comparison in the main P1.2 table mixes epochs/vision
states: B2 (best e1) vs B2G (best e3) and B3L (best e1) vs B3 (best e3).  This
script compares all four runs at epoch 1 and at epoch 3, using the existing
best-checkpoint detailed JSONs where they coincide with the requested epoch
and the checkpoint_epoch_{N}.pt evaluations otherwise.

Reports per-model metrics and the 2x2 contrasts:
  head:  split - shared   (B3L-B2 under weighted; B3-B2G under grouped)
  loss:  grouped - weighted (B2G-B2 under shared; B3-B3L under split)
  interaction: B3 - B2G - B3L + B2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .bootstrap_v22 import episode_table, paired_bootstrap

MODELS = ("B2", "B2G", "B3", "B3L")
RUN_NAMES = {
    "B2": "B2_causal_relarm_no_language",
    "B2G": "B2G_causal_relarm_grouped_no_language",
    "B3": "B3_causal_split_no_language",
    "B3L": "B3L_causal_split_weighted_no_language",
}
# best-checkpoint epoch for each run (must match JSON checkpoint_epoch)
BEST_EPOCH = {"B2": 1, "B2G": 3, "B3": 3, "B3L": 1}
# epochs that are NOT the best checkpoint and therefore need explicit eval
EXTRA_EPOCHS = {(m, e) for m in MODELS for e in (1, 3) if BEST_EPOCH[m] != e}
EPOCHS = (1, 3)
SPLITS = ("val", "blind")
TASK_ORDER = {
    "val": ["turn_switch"],
    "blind": ["click_alarmclock", "place_a2b_right", "handover_mic"],
}
CONTRASTS = [
    ("head: split-shared (weighted)", "B3L", "B2"),
    ("head: split-shared (grouped)", "B3", "B2G"),
    ("loss: grouped-weighted (shared)", "B2G", "B2"),
    ("loss: grouped-weighted (split)", "B3", "B3L"),
]
METRICS = (
    ("exec16_fw", "Exec16 fw"),
    ("exec16_te", "Exec16 task-eq"),
    ("prefix1_fw", "Prefix1"),
    ("active_fw", "Active"),
    ("delta_fw", "Delta"),
    ("full32_fw", "Full32"),
    ("grip16_fw", "Grip16"),
    ("event_f1_micro", "EventF1 micro"),
    ("event_f1_te", "EventF1 task-eq"),
)


def _fmt(value: Any, digits: int = 5) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def summarize(data: dict[str, Any], split: str) -> dict[str, Any]:
    by_task = data["splits"][split]["by_task"]
    frames = sum(int(t["frames"]) for t in by_task.values())

    def fw(key: str) -> float | None:
        items = [
            (float(t["metrics"][key]["frame_weighted"]), int(t["frames"]))
            for t in by_task.values()
            if t["metrics"].get(key, {}).get("frame_weighted") is not None
        ]
        if not items:
            return None
        return sum(v * f for v, f in items) / sum(f for _, f in items)

    def te(key: str) -> float | None:
        values = [
            float(t["metrics"][key]["frame_weighted"])
            for t in by_task.values()
            if t["metrics"].get(key, {}).get("frame_weighted") is not None
        ]
        return _mean(values)

    tp = sum(float(t["gripper_events"]["overall"].get("tp") or 0) for t in by_task.values())
    fp = sum(float(t["gripper_events"]["overall"].get("fp") or 0) for t in by_task.values())
    fn = sum(float(t["gripper_events"]["overall"].get("fn") or 0) for t in by_task.values())
    micro = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else None
    task_f1 = [
        t["gripper_events"]["overall"]["f1"]
        for t in by_task.values()
        if t["gripper_events"]["overall"].get("f1") is not None
    ]
    out = {
        "frames": frames,
        "exec16_fw": fw("prefix_16_l1"),
        "exec16_te": te("prefix_16_l1"),
        "prefix1_fw": fw("prefix_1_l1"),
        "active_fw": fw("active16_l1"),
        "delta_fw": fw("delta16_l1"),
        "full32_fw": fw("l1"),
        "grip16_fw": fw("gripper16"),
        "raw16_fw": fw("raw16"),
        "event_tp": tp,
        "event_fp": fp,
        "event_fn": fn,
        "event_f1_micro": micro,
        "event_f1_te": _mean([float(v) for v in task_f1]) if task_f1 else None,
        "by_task": {
            task: {
                "frames": int(t["frames"]),
                "exec16": float(t["metrics"]["prefix_16_l1"]["frame_weighted"]),
                "event_f1": t["gripper_events"]["overall"].get("f1"),
                "tp": t["gripper_events"]["overall"].get("tp"),
                "fp": t["gripper_events"]["overall"].get("fp"),
                "fn": t["gripper_events"]["overall"].get("fn"),
            }
            for task, t in by_task.items()
        },
    }
    out["by_task"] = {
        task: out["by_task"][task]
        for task in TASK_ORDER[split]
        if task in out["by_task"]
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detailed_dir",
        default="experiments/robotwin_v2/results/mini_ablations/v22/detailed",
    )
    parser.add_argument(
        "--same_epoch_dir",
        default="experiments/robotwin_v2/results/mini_ablations/v22/detailed_same_epoch",
    )
    parser.add_argument(
        "--tables",
        default="experiments/robotwin_v2/results/mini_ablations/v22/same_epoch_tables.md",
    )
    parser.add_argument(
        "--output",
        default="experiments/robotwin_v2/results/mini_ablations/v22/same_epoch_analysis.json",
    )
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()

    detailed_dir = Path(args.detailed_dir)
    same_epoch_dir = Path(args.same_epoch_dir)
    datasets: dict[tuple[str, int], dict[str, Any]] = {}
    sources: dict[str, str] = {}
    for model in MODELS:
        run = RUN_NAMES[model]
        best_path = detailed_dir / f"{run}.json"
        best = json.loads(best_path.read_text(encoding="utf-8"))
        if int(best.get("checkpoint_epoch") or 0) != BEST_EPOCH[model]:
            raise SystemExit(
                f"best checkpoint epoch mismatch for {model}: expected {BEST_EPOCH[model]}, "
                f"got {best.get('checkpoint_epoch')} in {best_path}"
            )
        for epoch in EPOCHS:
            if BEST_EPOCH[model] == epoch:
                datasets[(model, epoch)] = best
                sources[f"{model}/e{epoch}"] = str(best_path)
            else:
                path = same_epoch_dir / f"{run}__ep{epoch}.json"
                if not path.exists():
                    raise SystemExit(f"missing same-epoch evaluation: {path}")
                data = json.loads(path.read_text(encoding="utf-8"))
                if int(data.get("checkpoint_epoch") or 0) != epoch:
                    raise SystemExit(
                        f"epoch mismatch in {path}: expected {epoch}, got {data.get('checkpoint_epoch')}"
                    )
                datasets[(model, epoch)] = data
                sources[f"{model}/e{epoch}"] = str(path)

    metrics: dict[str, Any] = {}
    for epoch in EPOCHS:
        for model in MODELS:
            for split in SPLITS:
                metrics[f"{epoch}/{model}/{split}"] = summarize(datasets[(model, epoch)], split)

    contrasts: dict[str, Any] = {}
    for epoch in EPOCHS:
        for split in SPLITS:
            for name, a, b in CONTRASTS:
                ma = metrics[f"{epoch}/{a}/{split}"]
                mb = metrics[f"{epoch}/{b}/{split}"]
                entry: dict[str, Any] = {"a": a, "b": b}
                for key, _ in METRICS:
                    va, vb = ma.get(key), mb.get(key)
                    entry[key] = float(va - vb) if va is not None and vb is not None else None
                # per-task Exec16 contrast
                entry["by_task_exec16"] = {
                    task: float(ma["by_task"][task]["exec16"] - mb["by_task"][task]["exec16"])
                    for task in TASK_ORDER[split]
                    if task in ma["by_task"] and task in mb["by_task"]
                }
                ta = episode_table(datasets[(a, epoch)], split)
                tb = episode_table(datasets[(b, epoch)], split)
                boot = paired_bootstrap(ta, tb, split, n_boot=args.n_boot, seed=0)
                entry["bootstrap"] = boot
                contrasts[f"e{epoch}/{split}/{name}"] = entry
            # interaction: B3 - B2G - B3L + B2
            inter: dict[str, Any] = {}
            for key, _ in METRICS:
                vals = [
                    metrics[f"{epoch}/{m}/{split}"].get(key) for m in ("B3", "B2G", "B3L", "B2")
                ]
                inter[key] = float(vals[0] - vals[1] - vals[2] + vals[3]) if all(
                    v is not None for v in vals
                ) else None
            contrasts[f"e{epoch}/{split}/interaction: (B3-B2G)-(B3L-B2)"] = inter

    output = {
        "note": "Same-epoch 2x2 decoupling; Exec16/Prefix1/Active/Delta/Full32 are normalized weighted L1 (gripper weight 0.2). Event F1 is detailed-eval +/-1 teacher-forced, pooled micro (and task-equal). Bootstrap is task-equal, episode-paired, RNG seed 0.",
        "sources": sources,
        "metrics": metrics,
        "contrasts": contrasts,
        "bootstrap_seed": 0,
        "n_boot": args.n_boot,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []
    lines.append("### TS1. 同 epoch 2×2 详细评估（best.pt 与指定 epoch checkpoint 对齐）")
    lines.append("")
    lines.append(
        "| Epoch | Model | Split | Exec16 fw | Exec16 task-eq | Prefix1 | Active | Full32 | Grip16 | EventF1 micro | EventF1 task-eq | per-task Exec16 (click/place/handover) |"
    )
    lines.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for epoch in EPOCHS:
        for model in MODELS:
            for split in SPLITS:
                m = metrics[f"{epoch}/{model}/{split}"]
                per_task = (
                    "/".join(f"{v['exec16']:.5f}" for v in m["by_task"].values())
                    if len(m["by_task"]) > 1
                    else f"{m['by_task'][list(m['by_task'])[0]]['exec16']:.5f}"
                )
                lines.append(
                    f"| {epoch} | {model} | {split} | {_fmt(m['exec16_fw'])} | {_fmt(m['exec16_te'])} | "
                    f"{_fmt(m['prefix1_fw'])} | {_fmt(m['active_fw'])} | {_fmt(m['full32_fw'])} | "
                    f"{_fmt(m['grip16_fw'])} | {_fmt(m['event_f1_micro'], 4)} | {_fmt(m['event_f1_te'], 4)} | {per_task} |"
                )
    lines.append("")
    lines.append("### TS2. 同 epoch 2×2 对比（A − B；Exec16 负值表示 A 更好）")
    lines.append("")
    lines.append(
        "| Epoch | Split | Contrast (A vs B) | Exec16 fw Δ | Exec16 task-eq Δ | 95% CI (task-eq, paired) | P(A lower) | EventF1 task-eq Δ | 95% CI | Prefix1 Δ | Active Δ | Grip16 Δ | per-task Exec16 Δ (blind: click/place/handover; val: turn_switch) |"
    )
    lines.append("| ---: | --- | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |")
    for epoch in EPOCHS:
        for split in SPLITS:
            for name, a, b in CONTRASTS:
                entry = contrasts[f"e{epoch}/{split}/{name}"]
                boot = entry["bootstrap"]
                ex = boot["exec16"]
                ev = boot["event_f1"]
                ci_ex = ex.get("ci95") or [None, None]
                ci_ev = ev.get("ci95") or [None, None]
                per_task = "/".join(f"{v:+.5f}" for v in entry["by_task_exec16"].values())
                lines.append(
                    f"| {epoch} | {split} | {name} ({a} vs {b}) | {_fmt(entry['exec16_fw'])} | "
                    f"{_fmt(entry['exec16_te'])} | {_fmt(ci_ex[0])}..{_fmt(ci_ex[1])} | "
                    f"{_fmt(ex.get('prob_a_lower'), 3)} | {_fmt(entry['event_f1_te'], 4)} | "
                    f"{_fmt(ci_ev[0], 4)}..{_fmt(ci_ev[1], 4)} | {_fmt(entry['prefix1_fw'])} | "
                    f"{_fmt(entry['active_fw'])} | {_fmt(entry['grip16_fw'])} | {per_task} |"
                )
            inter = contrasts[f"e{epoch}/{split}/interaction: (B3-B2G)-(B3L-B2)"]
            lines.append(
                f"| {epoch} | {split} | interaction (B3−B2G−B3L+B2) | {_fmt(inter.get('exec16_fw'))} | "
                f"{_fmt(inter.get('exec16_te'))} | – | – | {_fmt(inter.get('event_f1_te'), 4)} | – | "
                f"{_fmt(inter.get('prefix1_fw'))} | {_fmt(inter.get('active_fw'))} | {_fmt(inter.get('grip16_fw'))} | – |"
            )
    lines.append("")
    lines.append(
        f"注：TS2 的 Exec16/EventF1 task-eq Δ 为点估计；95% CI 与 P 值来自 episode 配对 bootstrap（task-equal，B={args.n_boot}，RNG seed 0）；"
        "EventF1 为 teacher-forced ±1 步。fw=frame-weighted；"
        "Grip16 为首 16 步原始夹爪 MAE；Active/Delta/Prefix1 定义同报告 §0 指标定义。"
    )
    tables = Path(args.tables)
    tables.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} and {tables}")


if __name__ == "__main__":
    main()
