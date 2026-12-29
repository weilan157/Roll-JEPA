"""Shared config for the unseen-task few-shot experiment (libero_90).

The epoch-44 checkpoint has ``task_embedding`` with 40 rows (the 4 seen
suites).  For an unseen ``libero_90`` task we add ONE new row (index 40) and
evaluate with ``--fixed_task_id 40``.  The training dataset only contains the
unseen tasks, so every sample's local task id (0..N-1) is mapped to the new
global row 40.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG = PROJECT_ROOT / "configs/roll_jepa_local_train.yaml"
DEFAULT_BASE_CHECKPOINT = PROJECT_ROOT / "checkpoints/roll_jepa_40tasks/checkpoint_epoch_44.pt"
NEW_TASK_ID = 40


def load_task_names():
    import torch
    ck = torch.load(DEFAULT_BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    return list(ck["task_names"])
