"""Plan-conditioned dataset and collator for Roll-JEPA V2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import Dataset, default_collate

from .schema import TaskPlan, load_plan_table
from .text import build_role_phrases, collate_field_ids, field_ids_for_step


class PlanConditionedDataset(Dataset):
    """Wrap a RoboTwin frame dataset and attach the current-subtask semantics.

    The first V2 release uses one global ``step_index`` per dataset (normally
    the current subtask).  Later versions can replace this wrapper with one that
    samples the currently active subtask from oracle or learned progress labels.
    """

    def __init__(
        self,
        base_dataset: Any,
        plans: Mapping[str, TaskPlan],
        *,
        step_index: int = 0,
    ) -> None:
        self.base_dataset = base_dataset
        self.plans = dict(plans)
        self.step_index = int(step_index)
        task_names = list(getattr(base_dataset, "task_names", []))
        if not task_names:
            raise ValueError("base_dataset must expose a non-empty task_names list")
        missing = [name for name in task_names if name not in self.plans]
        if missing:
            raise KeyError(
                "Missing structured plans for tasks: " + ", ".join(sorted(missing)[:5])
                + (f" (+{len(missing) - 5} more)" if len(missing) > 5 else "")
            )
        self.task_names = task_names
        for plan in self.plans.values():
            plan.task_at(self.step_index)  # validate the global step index

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = dict(self.base_dataset[index])
        if "task_id" not in sample:
            raise KeyError("base_dataset samples must contain task_id")
        task_id = int(sample["task_id"])
        if not 0 <= task_id < len(self.task_names):
            raise IndexError(f"task_id {task_id} outside task_names")
        task_name = self.task_names[task_id]
        plan = self.plans[task_name]
        step = plan.task_at(self.step_index)
        sample["role_phrases"] = build_role_phrases(plan, self.step_index)
        sample["field_ids"] = field_ids_for_step(step)
        return sample


def v2_collate_fn(samples: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate tensors while keeping per-sample role phrases as Python objects."""
    if not samples:
        raise ValueError("samples must not be empty")
    copied = [dict(sample) for sample in samples]
    phrases = [sample.pop("role_phrases") for sample in copied]
    fields = [sample.pop("field_ids") for sample in copied]
    batch = default_collate(copied)
    batch["role_phrases"] = phrases
    batch["field_ids"] = collate_field_ids(fields)
    return batch


def make_v2_dataset(config: Any, base_dataset: Any | None = None) -> PlanConditionedDataset:
    """Create the plan-conditioned dataset from a config."""
    from dataloader.robotwin_dataset import create_jepa_dataset  # legacy data layer

    plans_path = config.dataset.get("plans_path")
    if not plans_path:
        raise ValueError("dataset.plans_path is required for V2 training")
    path = Path(plans_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Structured plan table not found: {path}. "
            "Create/audit the per-task plans before training (see plans/README.md)."
        )
    plans = load_plan_table(str(path))
    if base_dataset is None:
        base_dataset = create_jepa_dataset(config)
    return PlanConditionedDataset(
        base_dataset,
        plans,
        step_index=int(config.dataset.get("plan_step_index", 0)),
    )


__all__ = ["PlanConditionedDataset", "make_v2_dataset", "v2_collate_fn"]
