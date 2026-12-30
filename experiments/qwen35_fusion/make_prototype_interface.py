"""Build prototype-condition encoders for the condition-initialization ablation.

The base interface MLP ends in a Linear layer. By zeroing that layer's weight
and setting its bias to a prototype vector, the encoder becomes a constant
readout of that prototype for every condition. This is used only with
``--trainable adapter`` (the condition encoder stays frozen) and diagnoses how
much the *initialization* of the unseen task embedding matters relative to the
learned Qwen condition.

Two prototypes are built:
  * ``mean``    - mean of the 40 base task embeddings (the previous pipeline's
                  row-40 initialization);
  * ``nearest`` - the base task embedding whose plan is most similar under
                  IDF-weighted per-step field matching.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.labels import load_condition_labels
from experiments.qwen35_fusion.model_io import inspect_checkpoint


DEFAULT_OUT = PROJECT_ROOT / "experiments/qwen35_fusion/runs/fewshot_ablation/prototype_interfaces"
UNSEEN_TASKS = {
    "ks10_close": "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet",
    "ks2_open": "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
    "ks3_stove": "KITCHEN_SCENE3_turn_on_the_stove",
    "ks5_close": "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet",
    "lr6_pudding": "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate",
}
STOPWORDS = {
    "the", "of", "a", "an", "on", "in", "to", "and", "it", "them", "both",
    "with", "at", "from", "for", "into",
}


def step_tokens(step) -> set[str]:
    tokens = {
        "S:" + step.skill,
        "R:" + step.relation,
        "G:" + step.gripper,
        "D:" + step.direction,
    }
    for word in re.findall(r"[a-z0-9]+", (step.source + " " + step.target).lower()):
        if word not in STOPWORDS:
            tokens.add("W:" + word)
    return tokens


def nearest_base_task(
    condition, base_names: list[str], base_conditions, weights: dict[str, float]
) -> tuple[int, str, float]:
    query_steps = [step_tokens(step) for step in condition.steps]

    def similarity(a: set[str], b: set[str]) -> float:
        inter = sum(weights.get(token, 1.0) for token in a & b)
        union = sum(weights.get(token, 1.0) for token in a | b)
        return inter / union if union else 0.0

    best: tuple[float, int, str] | None = None
    for index, name in enumerate(base_names):
        base_steps = [step_tokens(step) for step in base_conditions[name].steps]
        score = sum(
            max(similarity(query, candidate) for candidate in base_steps)
            for query in query_steps
        ) / len(query_steps)
        if best is None or score > best[0]:
            best = (score, index, name)
    assert best is not None
    return best[1], best[2], best[0]


def write_constant_interface(
    payload: dict, vector: torch.Tensor, destination: Path, description: str
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    updated = copy.deepcopy(payload)
    state_dict = updated["interface_state_dict"]
    state_dict["output.4.weight"] = torch.zeros_like(state_dict["output.4.weight"])
    state_dict["output.4.bias"] = vector.detach().float().clone()
    updated["metadata"] = dict(updated.get("metadata", {}))
    updated["metadata"]["prototype_init"] = description
    torch.save(updated, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt",
    )
    parser.add_argument(
        "--base-interface",
        type=Path,
        default=PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/fusion_interface.pt",
    )
    parser.add_argument(
        "--labels-40",
        type=Path,
        default=PROJECT_ROOT / "experiments/qwen35_fusion/runs/condition_labels.json",
    )
    parser.add_argument(
        "--labels-unseen",
        type=Path,
        default=PROJECT_ROOT / "experiments/qwen35_fusion/runs/libero90_qwen_labels_v2.json",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    checkpoint = inspect_checkpoint(args.base_checkpoint)
    base_names = list(checkpoint["task_names"])
    embeddings = checkpoint["model_state_dict"]["task_embedding.weight"].float()
    base_conditions = load_condition_labels(args.labels_40)
    unseen_conditions = load_condition_labels(args.labels_unseen)
    payload = torch.load(args.base_interface, map_location="cpu", weights_only=False)

    write_constant_interface(
        payload,
        embeddings.mean(dim=0),
        args.out / "mean/fusion_interface.pt",
        "mean_of_base_task_embeddings",
    )

    all_steps = [
        step_tokens(step) for name in base_names for step in base_conditions[name].steps
    ]
    document_frequency = Counter(token for step in all_steps for token in step)
    total_steps = len(all_steps)
    weights = {}
    for token, frequency in document_frequency.items():
        idf = math.log((total_steps + 1) / (frequency + 1)) + 1.0
        weights[token] = idf * {
            "S:": 2.5, "R:": 2.0, "D:": 1.0, "G:": 0.5, "W:": 1.0
        }.get(token[:2], 1.0)

    mapping = {}
    for short, name in UNSEEN_TASKS.items():
        index, base_name, score = nearest_base_task(
            unseen_conditions[name], base_names, base_conditions, weights
        )
        write_constant_interface(
            payload,
            embeddings[index],
            args.out / f"nearest/{short}.pt",
            f"nearest_step_aligned:{index}:{base_name}",
        )
        mapping[short] = {
            "task": name,
            "nearest_index": index,
            "nearest_name": base_name,
            "similarity": round(score, 4),
        }
        print(f"{short} -> [{index}] {base_name} (sim={score:.3f})")

    (args.out / "prototype_mapping.json").write_text(
        json.dumps(
            {"mean_rows": len(base_names), "nearest": mapping},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(f"wrote prototype interfaces under {args.out}")


if __name__ == "__main__":
    main()
