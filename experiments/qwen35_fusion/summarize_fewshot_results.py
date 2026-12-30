"""Aggregate the few-shot ablation artifacts into one machine-readable summary.

Reads:
  * ``runs/fewshot_ablation/results/*.json``  (5-trial screening matrix runs)
  * ``runs/fewshot_ablation/eval10/*/summary.json`` (10-trial validation)
  * ``runs/fewshot_ablation/analysis/embedding_shift.json``
  * ``runs/fewshot_ablation/prototype_interfaces/prototype_mapping.json``
Writes ``results/fewshot_ablation_summary.json`` (tracked by git) and prints
markdown tables used in ``FEWSHOT_ABLATION.md``.
"""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS = PROJECT_ROOT / "experiments/qwen35_fusion/runs/fewshot_ablation"
RESULTS = RUNS / "results"
OUT = PROJECT_ROOT / "experiments/qwen35_fusion/results/fewshot_ablation_summary.json"

TASKS = {
    "ks10_close": "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet",
    "ks2_open": "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
    "ks3_stove": "KITCHEN_SCENE3_turn_on_the_stove",
    "ks5_close": "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet",
    "lr6_pudding": "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate",
}
PARAM_COUNTS = {
    "vision_adapter": 5_522_560,
    "action_head": 3_016_318,
    "future_branch": 3_299_072,
    "task_projection": 147_840,
    "condition_interface": 193_824,
    "resnet18_backbone_frozen": 11_186_132,
}
# Historical baseline from experiments/unseen_fewshot/RESULT_ADAPTER.md:
# adapter-only, row-40 embedding initialised to the mean of the 40 base rows,
# 3 epochs, batch 8, lr 2e-5, seed 8, 10 trials per task.
PRIOR_MEAN_INIT = {
    "source": "experiments/unseen_fewshot/RESULT_ADAPTER.md (Experiment 2)",
    "description": "adapter-only + mean-of-40 base task embeddings; 3 epochs, batch 8, lr 2e-5, seed 8, 10 trials/task",
    "k": {
        "1": {"ks10_close": 0, "ks2_open": 0, "ks3_stove": 10, "ks5_close": 6, "lr6_pudding": 0},
        "3": {"ks10_close": 10, "ks2_open": 9, "ks3_stove": 10, "ks5_close": 10, "lr6_pudding": 6},
        "5": {"ks10_close": 10, "ks2_open": 10, "ks3_stove": 10, "ks5_close": 10, "lr6_pudding": 10},
        "10": {"ks10_close": 10, "ks2_open": 10, "ks3_stove": 10, "ks5_close": 10, "lr6_pudding": 9},
    },
}


def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_record(data: dict) -> dict:
    config = data.get("config", {})
    return {
        "name": data["name"],
        "k": config.get("k"),
        "trainable": config.get("trainable"),
        "epochs": config.get("epochs", 3),
        "batch_size": config.get("batch_size", 8),
        "lr": config.get("lr", 2e-5),
        "interface_lr": config.get("interface_lr"),
        "views": config.get("views"),
        "trials_per_task": config.get("trials", 5),
        "max_steps": config.get("max_steps", 500),
        "successes": data["total_successes"],
        "episodes": data["total_episodes"],
        "success_rate": data["success_rate"],
        "per_task": {short: task.get("successes") for short, task in data["tasks"].items()},
        "config": config,
    }


def main() -> None:
    runs = []
    for path in sorted(RESULTS.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "total_successes" in data:
            runs.append(run_record(data))

    validation = {}
    for path in sorted((RUNS / "eval10").glob("*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        validation[data["name"]] = {
            "config_name": data.get("config_name", data["name"]),
            "trials_per_task": data.get("trials", 10),
            "successes": data["total_successes"],
            "episodes": data["total_episodes"],
            "success_rate": data["success_rate"],
            "per_task": {short: task.get("successes") for short, task in data["tasks"].items()},
        }

    summary = {
        "date": "2026-12-31",
        "tasks": TASKS,
        "parameter_counts": PARAM_COUNTS,
        "screening_protocol": {
            "trials_per_task": 5,
            "max_steps": 500,
            "train_seed": 8,
            "eval_seed": 8,
            "epochs": 3,
            "batch_size": 8,
            "lr": 2e-5,
            "labels": "libero90_qwen_labels_v2.json",
            "base_checkpoint": "checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt",
            "base_interface": "checkpoints/llm_qwen35_fusion/fusion_interface.pt",
        },
        "prior_mean_init_baseline": PRIOR_MEAN_INIT,
        "runs": runs,
        "validation_10trials": validation,
        "embedding_shift": load_json(RUNS / "analysis/embedding_shift.json"),
        "prototype_mapping": load_json(RUNS / "prototype_interfaces/prototype_mapping.json"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {OUT} ({len(runs)} screening runs, {len(validation)} validation runs)")

    header = "| run | k | trainable | epochs | interface_lr | KS10 | KS2 | KS3 | KS5 | LR6 | total |"
    sep = "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    print("\n" + header + "\n" + sep)
    for record in runs:
        per = record["per_task"]
        cells = " | ".join(
            str(per.get(short, "?")) for short in ("ks10_close", "ks2_open", "ks3_stove", "ks5_close", "lr6_pudding")
        )
        print(
            f"| {record['name']} | {record['k']} | {record['trainable']} | "
            f"{record['epochs']} | {record['interface_lr']} | {cells} | "
            f"{record['successes']}/{record['episodes']} ({record['success_rate'] * 100:.0f}%) |"
        )


if __name__ == "__main__":
    main()
