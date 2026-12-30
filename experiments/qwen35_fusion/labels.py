"""Read/write offline Qwen condition labels and derive LIBERO instructions."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .schema import SCHEMA_VERSION, StructuredCondition


LABEL_FORMAT = "roll_jepa_qwen35_condition_labels"
LABEL_VERSION = 1
_SCENE_PREFIX = re.compile(
    r"^(?:KITCHEN_SCENE\d+|LIVING_ROOM_SCENE\d+|STUDY_SCENE\d+)_", re.IGNORECASE
)


def task_name_to_instruction(task_name: str) -> str:
    """Convert a LIBERO task directory name into a natural-language instruction."""
    text = _SCENE_PREFIX.sub("", str(task_name).strip())
    text = " ".join(text.replace("_", " ").split())
    return text or str(task_name).strip()


def write_condition_labels(
    path: str | Path,
    labels: Mapping[str, StructuredCondition],
    *,
    instructions: Mapping[str, str] | None = None,
    raw_outputs: Mapping[str, str] | None = None,
    latencies_ms: Mapping[str, float] | None = None,
    generator: Mapping[str, Any] | None = None,
) -> Path:
    """Write a label file. ``labels`` maps exact task names to valid conditions."""
    instructions = instructions or {}
    raw_outputs = raw_outputs or {}
    latencies_ms = latencies_ms or {}
    entries: dict[str, Any] = {}
    for task_name in sorted(labels):
        condition = labels[task_name]
        if not isinstance(condition, StructuredCondition):
            raise TypeError(f"labels[{task_name!r}] must be a StructuredCondition")
        entry: dict[str, Any] = {
            "instruction": instructions.get(task_name, task_name_to_instruction(task_name)),
            "condition": condition.to_dict(),
        }
        if task_name in raw_outputs:
            entry["raw_output"] = raw_outputs[task_name]
        if task_name in latencies_ms:
            entry["latency_ms"] = round(float(latencies_ms[task_name]), 3)
        entries[task_name] = entry

    payload = {
        "format": LABEL_FORMAT,
        "version": LABEL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": dict(generator or {}),
        "labels": entries,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def _read_payload(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Condition label file must contain a JSON object")
    if payload.get("format") != LABEL_FORMAT:
        raise ValueError(f"Unexpected label file format: {payload.get('format')!r}")
    if payload.get("version") != LABEL_VERSION:
        raise ValueError(f"Unsupported label file version: {payload.get('version')!r}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Label schema {payload.get('schema_version')!r} does not match {SCHEMA_VERSION!r}"
        )
    labels = payload.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("Condition label file has no labels")
    return payload


def load_condition_labels(path: str | Path) -> dict[str, StructuredCondition]:
    """Load valid conditions keyed by exact task name."""
    payload = _read_payload(path)
    result: dict[str, StructuredCondition] = {}
    for task_name, entry in payload["labels"].items():
        if not isinstance(entry, dict) or "condition" not in entry:
            raise ValueError(f"Malformed label entry for {task_name!r}")
        result[task_name] = StructuredCondition.from_dict(entry["condition"])
    return result


def load_label_entries(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load labels plus instruction/raw-output provenance."""
    return dict(_read_payload(path)["labels"])


__all__ = [
    "LABEL_FORMAT",
    "LABEL_VERSION",
    "load_condition_labels",
    "load_label_entries",
    "task_name_to_instruction",
    "write_condition_labels",
]
