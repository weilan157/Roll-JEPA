"""Raw LIBERO configs / mapping helpers for the small-dataset transfer test.

We fine-tune the epoch-44 model on ONE suite's small subset and evaluate it on
OTHER suites (task transfer).  The epoch-44 checkpoint's task_embedding has 40
rows ordered by ``checkpoint["task_names"]``; the small-suite dataset uses
local ids 0..9 (10 tasks), so we remap each sample's task_id to the global id.
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
DEFAULT_BASE_CONFIG = PROJECT_ROOT / "configs/roll_jepa_local_train.yaml"
DEFAULT_BASE_CHECKPOINT = PROJECT_ROOT / "checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt"


def load_task_names():
    import torch
    ck = torch.load(DEFAULT_BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    return list(ck["task_names"])


class TaskIdRemapDataset:
    """Wrap a small-suite dataset: map local task ids to global (40-task) ids,
    and report the global task_names list so the model embedding matches epoch44.
    """

    def __init__(self, base_dataset, local_task_names, global_task_names):
        self.base = base_dataset
        self.global_task_names = list(global_task_names)
        local_to_global = {i: global_task_names.index(n) for i, n in enumerate(local_task_names)}
        self._local_to_global = local_to_global
        # torch Dataset protocol uses these
        self.task_names = list(global_task_names)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        item = self.base[idx]
        local_id = int(item["task_id"])
        item = dict(item)
        item["task_id"] = self._local_to_global[local_id]
        return item

    def close(self):
        if hasattr(self.base, "close"):
            self.base.close()
