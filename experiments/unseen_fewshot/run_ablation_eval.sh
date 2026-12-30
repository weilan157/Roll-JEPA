#!/usr/bin/env bash
# Evaluate ablation runs (5 modes x 5 tasks) with 10 trials each.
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
      out="experiments/unseen_fewshot/eval/abl/${run}"
      if [ -f "$out/success_rates.json" ]; then
        continue
      fi
      echo "EVAL $run"
      python -u experiments/unseen_fewshot/eval_one_task.py \
        --config "experiments/unseen_fewshot/runs/$run/config_finetune.yaml" \
        --checkpoint "experiments/unseen_fewshot/runs/$run/checkpoint_finetune_epoch_3.pt" \
        --task_name "$t" --fixed_task_id 40 --num_trials 10 --num_workers 4 --seed 8 \
        --output_dir "$out"
      echo "DONE $run"
    done
  done
done
echo ALL_ABLATION_EVAL_DONE
