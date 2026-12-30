#!/usr/bin/env bash
# Evaluate the 25-task heads runs, 10 trials each.
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

MODE="${MODE:-heads}"
SEED="${SEED:-8}"
for tdir in experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224/*/; do
  t=$(basename "$tdir")
  run="k5_25t_${MODE}__${t}__s${SEED}"
  out="experiments/unseen_fewshot/eval/25tasks/${run}"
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
echo ALL_25_EVAL_DONE
