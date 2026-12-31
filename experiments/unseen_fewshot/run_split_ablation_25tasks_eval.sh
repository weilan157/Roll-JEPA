#!/usr/bin/env bash
# Evaluate A-E split adaptation checkpoints on the 25 unseen tasks (fixed row 40).
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SEED=8
while IFS= read -r name; do
  for tdir in experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224/*/; do
    t=$(basename "$tdir")
    run="k5_${name}__${t}__s${SEED}"
    out="experiments/unseen_fewshot/eval/split25/${run}"
    if [ -f "$out/success_rates.json" ]; then continue; fi
    if [ ! -f "experiments/unseen_fewshot/runs/$run/checkpoint_finetune_epoch_3.pt" ]; then
      echo "MISSING $run"; continue
    fi
    echo "EVAL $name $t"
    python -u experiments/unseen_fewshot/eval_one_task.py \
      --config "experiments/unseen_fewshot/runs/$run/config_finetune.yaml" \
      --checkpoint "experiments/unseen_fewshot/runs/$run/checkpoint_finetune_epoch_3.pt" \
      --task_name "$t" --fixed_task_id 40 --num_trials 10 --num_workers 4 --seed 8 \
      --output_dir "$out"
  done
done <<'LIST'
B_act_emb
C_adapter_emb
D_adapter_action
A_adapter_only
E_full
LIST
echo SPLIT_ABLATION_EVAL_DONE
