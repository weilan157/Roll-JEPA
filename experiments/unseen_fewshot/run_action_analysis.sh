#!/usr/bin/env bash
# Experiment 3c: base vs adapter action trajectories on 5 unseen tasks (ep 0)
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TASKS=(KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet KITCHEN_SCENE3_turn_on_the_stove KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate)
NAMES=(KS10 KS2 KS3 KS5 LR6)
for i in "${!TASKS[@]}"; do
  t="${TASKS[$i]}"; short="${NAMES[$i]}"
  python -u experiments/unseen_fewshot/action_trajectory_analysis.py \
    --task_name "$t" \
    --base_config experiments/unseen_fewshot/runs/frozen_baseline_41row/config_finetune.yaml \
    --base_ckpt experiments/unseen_fewshot/runs/frozen_baseline_41row/checkpoint_frozen_baseline.pt \
    --adapter_config "experiments/unseen_fewshot/runs/only_only_adapter__${short}__s8/config_finetune.yaml" \
    --adapter_ckpt "experiments/unseen_fewshot/runs/only_only_adapter__${short}__s8/checkpoint_finetune_epoch_3.pt" \
    --episode 0 --out "experiments/unseen_fewshot/analysis/action_${short}.json"
done
echo ACTION_ANALYSIS_DONE
