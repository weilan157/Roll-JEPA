#!/usr/bin/env bash
# Module ablation (A..E) on the 5 unseen libero_90 tasks, x3 seeds, no eval.
# Training only; evaluate selected runs afterwards with eval_one_task.py.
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
MODES=(embedding embedding_action embedding_action_adapter embedding_action_adapter_future heads)
SEEDS=("${SEEDS:-8}")

for mode in "${MODES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for i in "${!TASKS[@]}"; do
      t="${TASKS[$i]}"
      short="${NAMES[$i]}"
      run="abl_${mode}__${short}__s${seed}"
      echo "RUN $run"
      python -u experiments/unseen_fewshot/finetune_unseen_task.py \
        --small_root experiments/unseen_fewshot/data/libero90_5tasks \
        --task_name "$t" --run_name "$run" \
        --train_mode "$mode" --seed "$seed" \
        --epochs 3 --batch_size 8 --lr 2e-5 --num_workers 2
    done
  done
done
echo ALL_ABLATION_DONE
