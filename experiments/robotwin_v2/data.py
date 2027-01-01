"""Plan-conditioned dataset and collator for Roll-JEPA V2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch.utils.data import Dataset, default_collate

from .schema import TaskPlan, load_plan_table
from .text import build_role_phrases, collate_field_ids, field_ids_for_step


class PlanConditionedDataset(Dataset):
    """Wrap a RoboTwin frame dataset and attach the current-subtask semantics.

    V2.0 uses one global ``step_index`` per dataset (normally the first step)
    because RoboTwin caches do not contain ground-truth subtask boundaries.  The
    wrapper can also filter the underlying dataset to a task subset while
    remapping ``task_id`` into the filtered task vocabulary, which keeps train,
    validation and blind splits strictly disjoint without rebuilding caches.
    """

    def __init__(
        self,
        base_dataset: Any,
        plans: Mapping[str, TaskPlan],
        *,
        step_index: int = 0,
        include_tasks: Iterable[str] | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        self.plans = dict(plans)
        self.step_index = int(step_index)
        base_task_names = list(getattr(base_dataset, "task_names", []))
        if not base_task_names:
            raise ValueError("base_dataset must expose a non-empty task_names list")

        if include_tasks is None:
            self.task_names = base_task_names
            self._global_to_local = {index: index for index in range(len(base_task_names))}
            self.indices: list[int] | None = None
        else:
            selected = list(dict.fromkeys(str(name) for name in include_tasks))
            if not selected:
                raise ValueError("include_tasks must not be empty")
            unknown = sorted(set(selected) - set(base_task_names))
            if unknown:
                raise ValueError(
                    "include_tasks contains tasks absent from the dataset: "
                    + ", ".join(unknown)
                )
            selected_set = set(selected)
            self.task_names = [name for name in base_task_names if name in selected_set]
            self._global_to_local = {
                base_task_names.index(name): local
                for local, name in enumerate(self.task_names)
            }
            self.indices = self._filtered_indices(base_dataset, self._global_to_local)
            if not self.indices:
                raise ValueError("Task filter selected no frames")

        missing = [name for name in self.task_names if name not in self.plans]
        if missing:
            raise KeyError(
                "Missing structured plans for tasks: " + ", ".join(sorted(missing)[:5])
                + (f" (+{len(missing) - 5} more)" if len(missing) > 5 else "")
            )
        for plan in self.plans.values():
            plan.task_at(self.step_index)  # validate the global step index

    @staticmethod
    def _filtered_indices(
        base_dataset: Any,
        global_to_local: Mapping[int, int],
    ) -> list[int]:
        """Return base-dataset frame indices for the selected task IDs.

        The underlying RoboTwin dataset exposes episode metadata, so filtering
        does not decode any images.  Other datasets must provide the same
        ``episodes``/``ends`` contract when task filtering is requested.
        """
        episodes = getattr(base_dataset, "episodes", None)
        ends = getattr(base_dataset, "ends", None)
        if episodes is None or ends is None or len(episodes) != len(ends):
            raise ValueError(
                "Task filtering requires the base dataset to expose aligned "
                "episodes and ends metadata"
            )
        indices: list[int] = []
        for episode_index, episode in enumerate(episodes):
            task_id = int(episode[1])
            if task_id not in global_to_local:
                continue
            length = int(episode[2])
            end = int(ends[episode_index])
            start = end - length
            if start < 0 or length <= 0:
                raise ValueError(f"Invalid episode span for episode {episode_index}")
            indices.extend(range(start, end))
        return indices

    def __len__(self) -> int:
        if self.indices is not None:
            return len(self.indices)
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        base_index = int(self.indices[index]) if self.indices is not None else index
        sample = dict(self.base_dataset[base_index])
        if "task_id" not in sample:
            raise KeyError("base_dataset samples must contain task_id")
        global_task_id = int(sample["task_id"])
        if global_task_id not in self._global_to_local:
            raise IndexError(
                f"base task_id {global_task_id} is not part of the filtered split"
            )
        task_id = self._global_to_local[global_task_id]
        sample["task_id"] = task_id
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
    include_tasks = config.dataset.get("include_tasks", None)
    if include_tasks is not None:
        include_tasks = list(include_tasks)
    return PlanConditionedDataset(
        base_dataset,
        plans,
        step_index=int(config.dataset.get("plan_step_index", 0)),
        include_tasks=include_tasks,
    )


__all__ = ["PlanConditionedDataset", "make_v2_dataset", "v2_collate_fn"]
