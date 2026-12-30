#!/usr/bin/env bash
# 25 unseen libero_90 tasks, k=5, heads mode (the best ablation group), seed 8.
# Train only; evaluate afterwards with run_25tasks_eval.sh
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

MODE="${MODE:-heads}"
SEED="${SEED:-8}"
ROOT=experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224
for tdir in "$ROOT"/*/; do
  t=$(basename "$tdir")
  run="k5_25t_${MODE}__${t}__s${SEED}"
  if [ -f "experiments/unseen_fewshot/runs/$run/checkpoint_finetune_epoch_3.pt" ]; then
    continue
  fi
  echo "RUN $run"
  python -u experiments/unseen_fewshot/finetune_unseen_task.py \
    --small_root experiments/unseen_fewshot/data/libero90_25tasks \
    --task_name "$t" --run_name "$run" \
    --train_mode "$MODE" --seed "$SEED" \
    --epochs 3 --batch_size 8 --lr 2e-5 --num_workers 2
done
echo ALL_25_TRAIN_DONE
