"""Task definitions and data paths for the complex-task architecture study."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = Path("/home/weiqi/datasets/roll-jepa")

# Five unseen LIBERO-90 tasks with multi-step / relative / OOV structure.
# None of them appear in the 40-task base training set.
COMPLEX_TASKS = {
    "c1_bowl_drawer": "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet",
    "c2_moka_stove": "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove",
    "c3_red_mug_caddy": "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy",
    "c4_milk_basket": "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket",
    "c5_frying_pan": "KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it",
}

# Candidate 4-step stacking task excluded because the LIBERO-90 asset XML is
# broken in this checkout ("No geom with name new_salad_dressing_1_g0 exists"
# when rendering/resetting the environment). Kept for provenance.
EXCLUDED_COMPLEX_TASKS = {
    "c6_stack_bowls": "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray",
}

# Original five unseen tasks used in the previous few-shot ablation.
ORIGINAL_UNSEEN_TASKS = {
    "ks10_close": "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet",
    "ks2_open": "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet",
    "ks3_stove": "KITCHEN_SCENE3_turn_on_the_stove",
    "ks5_close": "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet",
    "lr6_pudding": "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate",
}

TRAIN_SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")

# Rendered wrist-only datasets (existing).
RENDERED_TRAIN_ROOT = DATASET_ROOT / "libero_40_hdf5_224"
RENDERED_COMPLEX_ROOT = DATASET_ROOT / "libero90_complex_5tasks" / "libero_90_hdf5_224"
RENDERED_UNSEEN_90_ROOT = (
    DATASET_ROOT / "libero90_5tasks_rendered" / "libero_90_hdf5_224"
)

# Raw HDF5 files (agentview, rewards, dones live here).
RAW_TRAIN_ROOT = DATASET_ROOT / "libero_dataset_original"
RAW_COMPLEX_DIR = DATASET_ROOT / "libero_dataset_original" / "libero_90_complex"
RAW_UNSEEN_90_DIR = DATASET_ROOT / "libero_dataset_original" / "libero_90_selected"

# Converted datasets with both wrist and agentview views + rewards/dones.
MULTIVIEW_TRAIN_ROOT = DATASET_ROOT / "libero_40_multiview_224"
MULTIVIEW_COMPLEX_ROOT = (
    DATASET_ROOT / "libero90_complex_5tasks_multiview_224"
)
MULTIVIEW_UNSEEN_90_ROOT = DATASET_ROOT / "libero90_5tasks_multiview_224"

LABELS_TRAIN = PROJECT_ROOT / "experiments/qwen35_fusion/runs/condition_labels.json"
LABELS_LIBERO90_V2 = (
    PROJECT_ROOT / "experiments/qwen35_fusion/runs/libero90_qwen_labels_v2.json"
)

BASE_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt"
)
BASE_INTERFACE = (
    PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/fusion_interface.pt"
)
# Action-native MLP fusion checkpoint from ZERO_SHOT_PI1.md (40 tasks x 3 demos,
# 5 epochs, interface_heads trainable). Used as the wrist-only baseline for the
# architecture extensions.
ACTION_NATIVE_MLP_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints/libero90_qwen35_fusion/zeroshot_an_mlp/fusion_checkpoint.pt"
)

RUNS_ROOT = PROJECT_ROOT / "experiments/qwen35_fusion/runs/arch_complex"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints/arch_complex"


__all__ = [
    "PROJECT_ROOT",
    "DATASET_ROOT",
    "COMPLEX_TASKS",
    "EXCLUDED_COMPLEX_TASKS",
    "ORIGINAL_UNSEEN_TASKS",
    "TRAIN_SUITES",
    "RENDERED_TRAIN_ROOT",
    "RENDERED_COMPLEX_ROOT",
    "RENDERED_UNSEEN_90_ROOT",
    "RAW_TRAIN_ROOT",
    "RAW_COMPLEX_DIR",
    "RAW_UNSEEN_90_DIR",
    "MULTIVIEW_TRAIN_ROOT",
    "MULTIVIEW_COMPLEX_ROOT",
    "MULTIVIEW_UNSEEN_90_ROOT",
    "LABELS_TRAIN",
    "LABELS_LIBERO90_V2",
    "BASE_CHECKPOINT",
    "BASE_INTERFACE",
    "ACTION_NATIVE_MLP_CHECKPOINT",
    "RUNS_ROOT",
    "CHECKPOINT_ROOT",
]
