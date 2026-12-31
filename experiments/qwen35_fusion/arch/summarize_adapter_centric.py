"""Aggregate adapter-centric results into Markdown tables and a JSON summary."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNS = PROJECT_ROOT / "experiments/qwen35_fusion/runs/arch_complex/eval"
OUT = PROJECT_ROOT / "experiments/qwen35_fusion/results/adapter_centric_summary.json"
TASKS = ["c1_bowl_drawer", "c2_moka_stove", "c3_red_mug_caddy", "c4_milk_basket", "c5_frying_pan"]

SCREEN_VARIANTS = [
    ("control_orig", "旧强基线配方（base adapter 2e-5, full head 2e-5, interface 1e-4）"),
    ("adapter_high_full", "base adapter 1e-4 + full head 2e-5"),
    ("adapter_high_frozen", "base adapter 1e-4 + action head frozen"),
    ("stable_residual", "base adapter 1e-4 + frozen action MLP + stable residual 2e-5"),
    ("cva_stable", "conditioned spatial adapter + stable residual"),
    ("cva_full", "conditioned spatial adapter + full action head"),
    ("lowrank_high", "base adapter 1e-4 + low-rank action adapter 1e-4"),
    ("lowrank_low", "base adapter 1e-4 + low-rank action adapter 2e-5"),
    ("two_stage_full_3ep", "adapter-first frozen head (10 ep) -> full action head 3 ep"),
]
REFERENCES = [
    ("baseline_strong_k3", "上一轮强基线（旧训练管线，interface_adapter_action）"),
    ("multiview_k3", "上一轮多视角（wrist+agentview）"),
]
TEN_TRIAL = [
    ("control_orig", "ac_control_orig_k3_t10", "旧强基线配方（10 trials/task）"),
    ("stable_residual", "ac_stable_residual_k3_t10", "base adapter 1e-4 + stable residual 2e-5（10 trials/task）"),
    ("lowrank_low", "ac_lowrank_low_k3_t10", "base adapter 1e-4 + low-rank action adapter 2e-5（10 trials/task）"),
]
SEED9 = [
    ("control_orig", "ac_control_orig_k3_s9", "旧强基线配方（seed 9, 5 trials/task）"),
    ("lowrank_low", "ac_lowrank_low_k3_s9", "base adapter 1e-4 + low-rank action adapter 2e-5（seed 9, 5 trials/task）"),
]
ZERO_SHOT = [
    ("lowrank_low", "ac_zeroshot_lowrank_low", "40 tasks x3 demos, low-rank action adapter"),
]


def _read(name: str):
    path = RUNS / name / "summary.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _row(name: str, display: str, description: str):
    data = _read(name)
    if data is None:
        return None, None
    cells = []
    for task in TASKS:
        entry = data.get("tasks", {}).get(task, {})
        cells.append(f"{entry.get('successes', 0)}/{entry.get('episodes', 0)}")
    total_s = int(data.get("total_successes", 0))
    total_e = int(data.get("total_episodes", 0))
    rate = total_s / max(total_e, 1)
    line = (
        f"| {display} | {description} | " + " | ".join(cells)
        + f" | {total_s}/{total_e} | {rate * 100:.0f}% |"
    )
    record = {
        "description": description,
        "trials": data.get("trials"),
        "total_successes": total_s,
        "total_episodes": total_e,
        "success_rate": rate,
        "tasks": {
            task: {
                "successes": data["tasks"].get(task, {}).get("successes", 0),
                "episodes": data["tasks"].get(task, {}).get("episodes", 0),
            }
            for task in TASKS
        },
    }
    return line, record


def _table(title: str, entries):
    line = ["", f"### {title}"]
    line.append("| run | description | C1 | C2 | C3 | C4 | C5 | total | rate |")
    line.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    records = {}
    for name, display, description in entries:
        row, record = _row(name, display, description)
        if row is not None:
            line.append(row)
            records[name] = record
    print("\n".join(line))
    return records


def main() -> None:
    screen_entries = [(f"ac_{key}_k3", key, desc) for key, desc in SCREEN_VARIANTS]
    screen_entries += [(name, name, desc) for name, desc in REFERENCES]
    screen = _table("5-trial screening (3-shot, 25 episodes)", screen_entries)
    validation = _table(
        "10-trial validation (3-shot, 50 episodes)",
        [(name, key, desc) for key, name, desc in TEN_TRIAL],
    )
    seed9 = _table(
        "second training seed (seed 9, 3-shot, 25 episodes)",
        [(name, key, desc) for key, name, desc in SEED9],
    )
    zero_shot = _table(
        "zero-shot (40 tasks x3 demos, 10 episodes)",
        [(name, key, desc) for key, name, desc in ZERO_SHOT],
    )
    summary = {
        "tasks": TASKS,
        "protocol": {
            "screening": {"k": 3, "epochs": 10, "batch_size": 8, "seed": 8, "trials": 5},
            "validation": {"trials": 10},
            "zero_shot": {"epochs": 5, "batch_size": 64, "trials": 2},
        },
        "screening_5_trial": screen,
        "validation_10_trial": validation,
        "seed9_5_trial": seed9,
        "zero_shot": zero_shot,
        "runs": screen,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
