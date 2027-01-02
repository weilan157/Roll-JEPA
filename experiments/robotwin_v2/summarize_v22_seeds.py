"""Build V2.2 P1.1 multi-seed tables from seed_analysis.json + train metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MODELS = ("B1", "B2", "B3")
MODEL_RUN = {
    "B1": ("B1_causal_qpos_no_language", "B1_causal_qpos_no_language_seed{seed}"),
    "B2": ("B2_causal_relarm_no_language", "B2_causal_relarm_no_language_seed{seed}"),
    "B3": ("B3_causal_split_no_language", "B3_causal_split_no_language_seed{seed}"),
}


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{float(value):.{digits}f}"


def load_train_metrics(run: str, dirs: list[Path]) -> dict[str, Any] | None:
    for directory in dirs:
        path = directory / f"{run}.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            vals = []
            for row in rows:
                val = (row.get("val") or {}).get("action_normalized_weighted_l1")
                vals.append(float(val) if val is not None else float("nan"))
            best_idx = min(range(len(vals)), key=lambda i: vals[i])
            return {
                "run": run,
                "epochs": len(rows),
                "stage1": vals[0] if len(vals) > 0 else None,
                "stage2": vals[1] if len(vals) > 1 else None,
                "stage3": vals[2] if len(vals) > 2 else None,
                "best_epoch": best_idx + 1,
                "best_val": vals[best_idx],
                "epoch3_val": vals[-1],
                "epoch_seconds": [row.get("epoch_seconds") for row in rows],
                "compute_minutes": sum(float(row.get("epoch_seconds", 0.0)) for row in rows) / 60.0,
            }
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed_analysis", default="experiments/robotwin_v2/results/mini_ablations/v22/seed_analysis.json")
    parser.add_argument("--v22_metrics", default="experiments/robotwin_v2/results/mini_ablations/v22/training_metrics")
    parser.add_argument("--p15_metrics", default="experiments/robotwin_v2/results/mini_ablations/training_metrics")
    parser.add_argument("--output", default="experiments/robotwin_v2/results/mini_ablations/v22/seed_tables.md")
    args = parser.parse_args()
    analysis = json.loads(Path(args.seed_analysis).read_text(encoding="utf-8"))
    metric_dirs = [Path(args.v22_metrics), Path(args.p15_metrics)]
    lines: list[str] = []
    lines.append("### T6. 多 seed 验证集 action L1（训练日志；固定 epoch3 与最佳 checkpoint 两种口径）")
    lines.append("")
    lines.append("| Model | Seed | Epoch1 | Epoch2 | Epoch3 | Best epoch | Best val L1 | Epoch3 val L1 | Compute min |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    train_summary: dict[str, dict[int, dict[str, Any]]] = {}
    for model in MODELS:
        for seed in (8, 17, 42):
            run = MODEL_RUN[model][0] if seed == 8 else MODEL_RUN[model][1].format(seed=seed)
            info = load_train_metrics(run, metric_dirs)
            if info is None:
                lines.append(f"| {model} | {seed} | - | - | - | - | - | - | - |")
                continue
            train_summary.setdefault(model, {})[seed] = info
            lines.append(
                f"| {model} | {seed} | {fmt(info['stage1'], 5)} | {fmt(info['stage2'], 5)} | {fmt(info['stage3'], 5)} | "
                f"{info['best_epoch']} | **{fmt(info['best_val'], 5)}** | {fmt(info['epoch3_val'], 5)} | {fmt(info['compute_minutes'], 1)} |"
            )
    lines.append("")
    lines.append("| Model | Seeds | Best epoch (per seed) | Best val L1 mean±std | Epoch3 val L1 mean±std |")
    lines.append("| --- | --- | --- | ---: | ---: |")
    for model in MODELS:
        entries = train_summary.get(model, {})
        if not entries:
            continue
        import numpy as np
        best_vals = [e["best_val"] for e in entries.values()]
        e3_vals = [e["epoch3_val"] for e in entries.values()]
        epochs = ",".join(str(e["best_epoch"]) for _, e in sorted(entries.items()))
        std = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        lines.append(
            f"| {model} | {','.join(str(s) for s in sorted(entries))} | {epochs} | "
            f"{np.mean(best_vals):.5f}±{std(best_vals):.5f} | {np.mean(e3_vals):.5f}±{std(e3_vals):.5f} |"
        )
    lines.append("")

    lines.append("### T7. 多 seed detailed 评估（task-equal〔task 内 episode-mean〕Exec16 / episode-equal Exec16 / task-equal Event F1）")
    lines.append("")
    lines.append("| Model | Seed | Split | checkpoint epoch | Task-eq Exec16 (ep-mean) | Episode-eq Exec16 | Task-eq Event F1 |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: |")
    seed_means: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for model in MODELS:
        model_seeds = analysis.get("seeds", {}).get(model, {})
        for seed, entry in sorted(model_seeds.items(), key=lambda kv: int(kv[0])):
            for split in ("val", "blind"):
                s = entry.get(split, {})
                seed_means.setdefault(model, {}).setdefault(split, []).append(s)
                lines.append(
                    f"| {model} | {seed} | {split} | {entry.get('checkpoint_epoch', '-')} | "
                    f"{fmt(s.get('task_equal_exec16'), 5)} | {fmt(s.get('episode_equal_exec16'), 5)} | {fmt(s.get('task_equal_event_f1'), 4)} |"
                )
    lines.append("")
    lines.append("| Model | Split | Seeds | Task-eq Exec16 (ep-mean) mean±std | Episode-eq Exec16 mean±std | Task-eq Event F1 mean±std |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: |")
    import numpy as np

    def mean_std(vals: list[float]) -> str:
        vals = [v for v in vals if v is not None]
        if not vals:
            return "-"
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return f"{float(np.mean(vals)):.5f}±{std:.5f}"

    for model in MODELS:
        for split in ("val", "blind"):
            rows = seed_means.get(model, {}).get(split, [])
            if not rows:
                continue
            lines.append(
                f"| {model} | {split} | {len(rows)} | {mean_std([r.get('task_equal_exec16') for r in rows])} | "
                f"{mean_std([r.get('episode_equal_exec16') for r in rows])} | {mean_std([r.get('task_equal_event_f1') for r in rows], )} |"
            )
    lines.append("")

    lines.append("### T8. Episode 配对 bootstrap（task-equal〔task 内 episode-mean〕；95% CI；B=2000）")
    lines.append("")
    lines.append("| Seed | Split | Pair (A vs B) | Exec16 diff A−B | 95% CI | P(A lower) | Event F1 diff A−B | 95% CI | P(A higher) |")
    lines.append("| ---: | --- | --- | ---: | --- | ---: | ---: | --- | ---: |")
    for key, item in sorted(analysis.get("bootstrap", {}).items()):
        seed, split, pair = key.split("/")
        ex = item["exec16"]
        ev = item["event_f1"]
        lines.append(
            f"| {seed.replace('seed', '')} | {split} | {pair.replace('_vs_', ' vs ')} | "
            f"{fmt(ex.get('task_equal_diff'), 5)} | {fmt((ex.get('ci95') or [None, None])[0], 5)}..{fmt((ex.get('ci95') or [None, None])[1], 5)} | "
            f"{fmt(ex.get('prob_a_lower'), 3)} | {fmt(ev.get('mean_diff_a_minus_b_task_equal'), 4)} | "
            f"{fmt((ev.get('ci95') or [None, None])[0], 4)}..{fmt((ev.get('ci95') or [None, None])[1], 4)} | {fmt(ev.get('prob_a_higher'), 3)} |"
        )
    lines.append("")
    lines.append(
        "注：T7/T8 的 Task-eq Exec16 为各任务内 episode-mean Exec16 的等权平均；"
        "§6.2/§6.4 detailed 表的 task-eq Exec16 为各任务 frame-weighted 的等权平均，"
        "两者差异 <0.3%，不改变结论。T8 的 Exec16 Δ 为 task-equal 点估计，"
        "95% CI 与 P 值来自 episode 配对 bootstrap（RNG seed 0，B=2000）；"
        "Event F1 Δ 为 task-equal（各任务 pooled micro F1 的等权平均）的 bootstrap 均值。"
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
