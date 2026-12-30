#!/usr/bin/env bash
# Experiment 1: Adapter-only on the same 25 unseen tasks as heads (seed 8, k=5)
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

MODE=only_adapter
SEED=8
for tdir in experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224/*/; do
  t=$(basename "$tdir")
  run="k5_25t_${MODE}__${t}__s${SEED}"
  if [ -f "experiments/unseen_fewshot/runs/$run/checkpoint_finetune_epoch_3.pt" ]; then continue; fi
  echo "RUN $run"
  python -u experiments/unseen_fewshot/finetune_unseen_task.py \
    --small_root experiments/unseen_fewshot/data/libero90_25tasks \
    --task_name "$t" --run_name "$run" \
    --train_mode "$MODE" --seed "$SEED" \
    --epochs 3 --batch_size 8 --lr 2e-5 --num_workers 2
done
echo ALL_25_ADAPTER_TRAIN_DONE
