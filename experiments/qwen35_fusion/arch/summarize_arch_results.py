"""Aggregate complex-task architecture evaluation summaries."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNS = PROJECT_ROOT / "experiments/qwen35_fusion/runs/arch_complex"
OUT = PROJECT_ROOT / "experiments/qwen35_fusion/results/arch_complex_summary.json"
TASKS = ["c1_bowl_drawer", "c2_moka_stove", "c3_red_mug_caddy", "c4_milk_basket", "c5_frying_pan"]
RUNS_TO_REPORT = [
    ("zero_shot", "baseline_mlp_zs", "wrist MLP interface (action-native, 40 tasks)"),
    ("zero_shot", "tca40_zs", "token cross-attention (40 tasks)"),
    ("zero_shot", "mv40_zs", "wrist+agentview fusion (40 tasks)"),
    ("zero_shot", "temporal40_zs", "wrist 3-frame temporal fusion (40 tasks)"),
    ("zero_shot", "flow40_zs_K1", "flow-matching K=1 (40 tasks)"),
    ("zero_shot", "flow40_zs_K8Q", "flow-matching K=8 + Q rerank (40 tasks)"),
    ("few_shot_k3", "baseline_strong_k3", "wrist baseline (interface_adapter_action, 10 ep, ilr 1e-4)"),
    ("few_shot_k3", "tca_k3", "token cross-attention (k=3)"),
    ("few_shot_k3", "multiview_k3", "wrist+agentview fusion (k=3)"),
    ("few_shot_k3", "temporal_k3", "wrist temporal fusion (k=3)"),
    ("few_shot_k3", "flowvq_k3_K1", "flow-matching K=1 (k=3)"),
    ("few_shot_k3", "flowvq_k3_K8Q", "flow-matching K=8 + Q rerank (k=3)"),
]


def main() -> None:
    summary = {"tasks": TASKS, "runs": {}}
    lines = ["| protocol | run | description | c1 | c2 | c3 | c4 | c5 | total |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for protocol, name, description in RUNS_TO_REPORT:
        path = RUNS / "eval" / name / "summary.json"
        if not path.exists():
            record = {"protocol": protocol, "description": description, "status": "missing"}
            summary["runs"][name] = record
            lines.append(f"| {protocol} | {name} | {description} | - | - | - | - | - | pending |")
            continue
        data = json.loads(path.read_text())
        per_task = {}
        cells = []
        for short in TASKS:
            entry = data["tasks"].get(short, {})
            if "successes" in entry:
                per_task[short] = f"{entry['successes']}/{entry['episodes']}"
                cells.append(str(entry["successes"]))
            else:
                per_task[short] = "missing"
                cells.append("-")
        record = {
            "protocol": protocol,
            "description": description,
            "trials_per_task": data.get("trials"),
            "total_successes": data.get("total_successes"),
            "total_episodes": data.get("total_episodes"),
            "success_rate": data.get("success_rate"),
            "per_task": per_task,
            "failed_eval": data.get("failed_eval", []),
        }
        summary["runs"][name] = record
        lines.append(
            f"| {protocol} | {name} | {description} | " + " | ".join(cells)
            + f" | {data.get('total_successes')}/{data.get('total_episodes')} |"
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("\n".join(lines))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
