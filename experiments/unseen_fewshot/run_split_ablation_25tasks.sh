#!/usr/bin/env bash
# Split adaptation capabilities: Adapter / Action MLP / Task Embedding on the
# 25 unseen libero_90 tasks (k=5, seed 8, 3 epochs, batch 8, lr 2e-5).
#   A_adapter_only : adapter, fixed mean embedding
#   B_act_emb      : action MLP, learned embedding
#   C_adapter_emb  : adapter + learned embedding (action MLP frozen)
#   D_adapter_action: adapter + action MLP (fixed mean embedding)
#   E_full         : adapter + action MLP + learned embedding
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

SEED=8
while IFS= read -r line; do
  name="${line%%|*}"
  mode="${line##*|}"
  for tdir in experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224/*/; do
    t=$(basename "$tdir")
    run="k5_${name}__${t}__s${SEED}"
    if [ -f "experiments/unseen_fewshot/runs/$run/checkpoint_finetune_epoch_3.pt" ]; then continue; fi
    echo "RUN $name $t"
    python -u experiments/unseen_fewshot/finetune_unseen_task.py \
      --small_root experiments/unseen_fewshot/data/libero90_25tasks \
      --task_name "$t" --run_name "$run" \
      --train_mode "$mode" --k_demos 5 --seed "$SEED" \
      --epochs 3 --batch_size 8 --lr 2e-5 --num_workers 2
  done
done <<'LIST'
A_adapter_only|only_adapter
B_act_emb|B_act_emb
C_adapter_emb|C_adapter_emb
D_adapter_action|D_adapter_action
E_full|E_full
LIST
echo SPLIT_ABLATION_TRAIN_DONE
