#!/usr/bin/env bash
# Single-module ablation: train ONE module only (on top of frozen base) so we
# can see which single module contributes the most.
# Modes: only_adapter, only_action, only_task_projection, only_future
#        (baseline = frozen base with new embedding row, no weights trained)
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

TASKS=(
KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet
KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet
KITCHEN_SCENE3_turn_on_the_stove
KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet
LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate
)
NAMES=(KS10 KS2 KS3 KS5 LR6)
MODES=(only_adapter only_action only_task_projection only_future)
SEED="${SEED:-8}"

for mode in "${MODES[@]}"; do
  for i in "${!TASKS[@]}"; do
    t="${TASKS[$i]}"
    short="${NAMES[$i]}"
    run="only_${mode}__${short}__s${SEED}"
    echo "RUN $run"
    python -u experiments/unseen_fewshot/finetune_unseen_task.py \
      --small_root experiments/unseen_fewshot/data/libero90_5tasks \
      --task_name "$t" --run_name "$run" \
      --train_mode "$mode" --seed "$SEED" \
      --epochs 3 --batch_size 8 --lr 2e-5 --num_workers 2
  done
done
echo ALL_SINGLE_TRAIN_DONE
