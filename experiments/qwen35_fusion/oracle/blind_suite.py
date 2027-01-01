"""Frozen blind task suite and oracle labels for D0-D3 diagnostics.

The suite is stored in ``blind_suite.json`` next to this file.  It is disjoint
from the 40 training tasks, the previous 5 complex tasks and the earlier 5
easy unseen tasks.  ``build_oracle_labels`` produces D1 labels by applying
small, explicitly recorded manual corrections to the current v2 labels.
"""

from __future__ import annotations

import json
from pathlib import Path

from experiments.qwen35_fusion.labels import (
    load_condition_labels,
    write_condition_labels,
)
from experiments.qwen35_fusion.schema import StructuredCondition

ORACLE_ROOT = Path(__file__).resolve().parent
SUITE_PATH = ORACLE_ROOT / "blind_suite.json"
ORACLE_LABELS_PATH = ORACLE_ROOT / "blind_oracle_labels.json"
V2_LABELS_PATH = ORACLE_ROOT.parent / "runs/libero90_qwen_labels_v2.json"


def load_suite(path: Path = SUITE_PATH) -> dict:
    return json.loads(Path(path).read_text())


def task_names() -> dict[str, str]:
    suite = load_suite()
    return {entry["id"]: entry["task_name"] for entry in suite["tasks"]}


def task_spec(task_id: str) -> dict:
    for entry in load_suite()["tasks"]:
        if entry["id"] == task_id:
            return entry
    raise KeyError(task_id)


def oracle_label_corrections() -> dict[str, dict]:
    """Manual semantic corrections applied on top of v2 labels for D1."""
    return {
        # "on top of it" means the top of the cabinet, not the top drawer itself.
        "b5_drawer_bowl_top": {
            "step": 2,
            "fields": {"target": "cabinet", "relation": "on"},
        },
        # The v2 target phrase does not express the required back-of-drawer placement.
        "b6_butter_back_drawer": {
            "step": 1,
            "fields": {"direction": "backward"},
        },
    }


def build_oracle_labels(out_path: Path = ORACLE_LABELS_PATH) -> dict[str, StructuredCondition]:
    """Create D1 oracle labels from v2 labels plus recorded manual corrections."""
    raw = load_condition_labels(V2_LABELS_PATH)
    ids = task_names()
    corrections = oracle_label_corrections()
    labels: dict[str, StructuredCondition] = {}
    for task_id, task_name in ids.items():
        if task_name not in raw:
            raise KeyError(f"Missing v2 label for {task_name}")
        payload = raw[task_name].to_dict()
        if task_id in corrections:
            correction = corrections[task_id]
            payload["steps"][correction["step"]].update(correction["fields"])
        labels[task_name] = StructuredCondition.from_dict(payload)
    write_condition_labels(
        out_path,
        labels,
        generator={
            "source": "libero90_qwen_labels_v2.json + manual corrections",
            "corrections": corrections,
        },
    )
    return labels


if __name__ == "__main__":
    labels = build_oracle_labels()
    print(f"wrote {ORACLE_LABELS_PATH} ({len(labels)} tasks)")
    for task_id, task_name in task_names().items():
        print(task_id, [(s.skill, s.source, s.target, s.relation, s.direction) for s in labels[task_name].steps])
