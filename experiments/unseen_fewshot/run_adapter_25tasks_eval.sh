#!/usr/bin/env bash
# Experiment 1 eval: adapter-only on 25 tasks + frozen baseline on 25 tasks
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SEED=8
for tdir in experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224/*/; do
  t=$(basename "$tdir")
  run="k5_25t_only_adapter__${t}__s${SEED}"
  out="experiments/unseen_fewshot/eval/25tasks/${run}"
  if [ ! -f "$out/success_rates.json" ]; then
    echo "EVAL adapter $run"
    python -u experiments/unseen_fewshot/eval_one_task.py \
      --config "experiments/unseen_fewshot/runs/$run/config_finetune.yaml" \
      --checkpoint "experiments/unseen_fewshot/runs/$run/checkpoint_finetune_epoch_3.pt" \
      --task_name "$t" --fixed_task_id 40 --num_trials 10 --num_workers 4 --seed 8 \
      --output_dir "$out"
    echo "DONE $run"
  fi
done
echo ADAPTER_EVAL_DONE

for tdir in experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224/*/; do
  t=$(basename "$tdir")
  run="k5_25t_only_adapter__${t}__s${SEED}"
  out="experiments/unseen_fewshot/eval/25tasks_frozen/$(basename $tdir)"
  if [ ! -f "$out/success_rates.json" ]; then
    echo "EVAL frozen $t"
    python -u experiments/unseen_fewshot/eval_one_task.py \
      --config "experiments/unseen_fewshot/runs/frozen_baseline_41row/config_finetune.yaml" \
      --checkpoint "experiments/unseen_fewshot/runs/frozen_baseline_41row/checkpoint_frozen_baseline.pt" \
      --task_name "$t" --fixed_task_id 40 --num_trials 10 --num_workers 4 --seed 8 \
      --output_dir "$out"
    echo "DONE frozen $t"
  fi
done
echo FROZEN_EVAL_DONE
