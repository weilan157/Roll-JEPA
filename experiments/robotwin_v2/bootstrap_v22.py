"""V2.2 multi-seed + paired episode-bootstrap analysis from detailed_eval JSONs.

Scans detailed evaluation JSONs (with per-task by_episode aggregates added in
V2.2), maps filenames to model/seed, reports per-seed metrics, seed mean/std,
and paired episode bootstrap CIs for key comparisons.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

SPLITS = ("val", "blind")
TASKS = {
    "val": ["turn_switch"],
    "blind": ["click_alarmclock", "place_a2b_right", "handover_mic"],
}
MODEL_ORDER = ["B1", "B2", "B3", "B2G", "B3L"]
PAIRS = [
    ("B1", "B2"),
    ("B2", "B3"),
    ("B1", "B3"),
    ("B2", "B2G"),
    ("B3", "B3L"),
    ("B2G", "B3L"),
    ("B2", "B3L"),
    ("B2G", "B3"),
]


def classify(name: str) -> tuple[str | None, int]:
    seed_match = re.search(r"seed(\d+)", name)
    seed = int(seed_match.group(1)) if seed_match else 8
    if "B2G_" in name:
        return "B2G", seed
    if "B3L_" in name:
        return "B3L", seed
    if "B2_causal_relarm" in name:
        return "B2", seed
    if "B3_causal_split" in name:
        return "B3", seed
    if "B1_causal_qpos" in name:
        return "B1", seed
    return None, seed


def episode_table(detailed: dict[str, Any], split: str) -> dict[str, dict[str, Any]]:
    tasks = detailed.get("splits", {}).get(split, {}).get("by_task", {})
    output: dict[str, dict[str, Any]] = {}
    for task, task_data in tasks.items():
        for ep, values in (task_data.get("by_episode") or {}).items():
            output[f"{task}/{ep}"] = {
                "task": task,
                "exec16_l1": values.get("exec16_l1"),
                "l1": values.get("l1"),
                "tp": values["events"]["left"]["tp"] + values["events"]["right"]["tp"],
                "fp": values["events"]["left"]["fp"] + values["events"]["right"]["fp"],
                "fn": values["events"]["left"]["fn"] + values["events"]["right"]["fn"],
            }
    return output


def f1_from_event_sums(tp: float, fp: float, fn: float) -> float | None:
    if 2 * tp + fp + fn == 0:
        return None
    return 2 * tp / (2 * tp + fp + fn)


def summarize_episode_table(table: dict[str, dict[str, Any]], split: str) -> dict[str, Any]:
    tasks = TASKS[split]
    per_task = {}
    exec_values, f1_values = [], []
    for task in tasks:
        rows = [v for k, v in table.items() if v["task"] == task]
        if not rows:
            continue
        exec_mean = float(np.mean([r["exec16_l1"] for r in rows if r["exec16_l1"] is not None]))
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        f1 = f1_from_event_sums(tp, fp, fn)
        per_task[task] = {"episodes": len(rows), "exec16_l1": exec_mean, "event_f1": f1, "event_tp": tp, "event_fp": fp, "event_fn": fn}
        exec_values.append(exec_mean)
        if f1 is not None:
            f1_values.append(f1)
    return {
        "task_equal_exec16": float(np.mean(exec_values)) if exec_values else None,
        "task_equal_event_f1": float(np.mean(f1_values)) if f1_values else None,
        "episode_equal_exec16": float(np.mean([r["exec16_l1"] for r in table.values() if r["exec16_l1"] is not None])),
        "episodes": len(table),
        "by_task": per_task,
    }


def paired_bootstrap(
    a: dict[str, dict[str, Any]],
    b: dict[str, dict[str, Any]],
    split: str,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    tasks = TASKS[split]
    keys = sorted(set(a) & set(b), key=lambda k: (a[k]["task"], int(k.split("/")[-1])))
    per_task_diffs = {}
    boot_exec = []
    boot_f1 = []
    for _ in range(n_boot):
        task_exec_diffs = []
        task_f1_diffs = []
        for task in tasks:
            task_keys = [k for k in keys if a[k]["task"] == task]
            if not task_keys:
                continue
            sample = rng.choice(len(task_keys), size=len(task_keys), replace=True)
            keys_s = [task_keys[i] for i in sample]
            a_exec = np.mean([a[k]["exec16_l1"] for k in keys_s])
            b_exec = np.mean([b[k]["exec16_l1"] for k in keys_s])
            task_exec_diffs.append(float(a_exec - b_exec))
            a_f1 = f1_from_event_sums(
                sum(a[k]["tp"] for k in keys_s), sum(a[k]["fp"] for k in keys_s), sum(a[k]["fn"] for k in keys_s)
            )
            b_f1 = f1_from_event_sums(
                sum(b[k]["tp"] for k in keys_s), sum(b[k]["fp"] for k in keys_s), sum(b[k]["fn"] for k in keys_s)
            )
            if a_f1 is not None and b_f1 is not None:
                task_f1_diffs.append(float(a_f1 - b_f1))
        if task_exec_diffs:
            boot_exec.append(float(np.mean(task_exec_diffs)))
        if task_f1_diffs:
            boot_f1.append(float(np.mean(task_f1_diffs)))
    for task in tasks:
        task_keys = [k for k in keys if a[k]["task"] == task]
        if not task_keys:
            continue
        per_task_diffs[task] = {
            "exec16_a_minus_b": float(np.mean([a[k]["exec16_l1"] - b[k]["exec16_l1"] for k in task_keys])),
            "episodes": len(task_keys),
        }
    return {
        "n_episodes": len(keys),
        "exec16": {
            "mean_diff_a_minus_b": float(np.mean([a[k]["exec16_l1"] - b[k]["exec16_l1"] for k in keys])),
            "task_equal_diff": float(np.mean(list(per_task_diffs[t]["exec16_a_minus_b"] for t in per_task_diffs))) if per_task_diffs else None,
            "ci95": [float(np.percentile(boot_exec, 2.5)), float(np.percentile(boot_exec, 97.5))] if boot_exec else None,
            "prob_a_lower": float(np.mean(np.array(boot_exec) < 0)) if boot_exec else None,
            "by_task": per_task_diffs,
            "bootstrap_samples": len(boot_exec),
        },
        "event_f1": {
            "mean_diff_a_minus_b_task_equal": float(np.mean(boot_f1)) if boot_f1 else None,
            "ci95": [float(np.percentile(boot_f1, 2.5)), float(np.percentile(boot_f1, 97.5))] if boot_f1 else None,
            "prob_a_higher": float(np.mean(np.array(boot_f1) > 0)) if boot_f1 else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detailed_dir", default="experiments/robotwin_v2/results/mini_ablations/v22/detailed")
    parser.add_argument("--output", default="experiments/robotwin_v2/results/mini_ablations/v22/seed_analysis.json")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument(
        "--bootstrap_seed",
        type=int,
        default=0,
        help="RNG seed for the paired bootstrap (independent of training seed).",
    )
    args = parser.parse_args()
    models: dict[str, dict[int, dict[str, Any]]] = {}
    for path in sorted(Path(args.detailed_dir).glob("*.json")):
        if path.name == "all_variants.json":
            continue
        model, seed = classify(path.name)
        if model is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        models.setdefault(model, {})[seed] = data
    output: dict[str, Any] = {
        "estimand": "task-equal, episode-paired bootstrap (Exec16 task-equal mean diff; event F1 task-equal diff)",
        "bootstrap_seed": args.bootstrap_seed,
        "n_boot": args.n_boot,
        "seeds": {},
        "bootstrap": {},
    }
    for model, seeds in models.items():
        output["seeds"][model] = {}
        for seed, data in sorted(seeds.items()):
            entry = {}
            for split in SPLITS:
                table = episode_table(data, split)
                entry[split] = summarize_episode_table(table, split)
            entry["checkpoint_epoch"] = data.get("checkpoint_epoch")
            output["seeds"][model][str(seed)] = entry
    # seed mean/std across available seeds
    output["seed_mean_std"] = {}
    for model, seeds in models.items():
        output["seed_mean_std"][model] = {}
        for split in SPLITS:
            rows = [output["seeds"][model][str(seed)][split] for seed in seeds]
            def agg(key: str) -> dict[str, Any]:
                vals = [r[key] for r in rows if r.get(key) is not None]
                if not vals:
                    return {"mean": None, "std": None, "n": 0}
                return {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "n": len(vals),
                    "values": vals,
                }
            output["seed_mean_std"][model][split] = {
                "task_equal_exec16": agg("task_equal_exec16"),
                "task_equal_event_f1": agg("task_equal_event_f1"),
                "episode_equal_exec16": agg("episode_equal_exec16"),
            }
    # paired bootstrap per seed
    for seed in sorted({s for seeds in models.values() for s in seeds}):
        for a, b in PAIRS:
            if a not in models or b not in models or seed not in models[a] or seed not in models[b]:
                continue
            for split in SPLITS:
                table_a = episode_table(models[a][seed], split)
                table_b = episode_table(models[b][seed], split)
                key = f"seed{seed}/{split}/{a}_vs_{b}"
                output["bootstrap"][key] = paired_bootstrap(
                    table_a, table_b, split, n_boot=args.n_boot, seed=args.bootstrap_seed
                )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
