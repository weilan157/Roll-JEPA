#!/usr/bin/env bash
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:/home/weiqi/datasets/roll-jepa/LIBERO-master${PYTHONPATH:+:$PYTHONPATH}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for k in 1 3 5 10; do
  python -u experiments/finetune_data_amount/finetune_from_epoch44.py \
    --subset_root "experiments/finetune_data_amount/data/subset_k${k}" \
    --run_name "ft_k${k}" --epochs 3 --batch_size 64 --num_workers 2 \
    > "experiments/finetune_data_amount/ft_k${k}.log" 2>&1
  echo "done ft_k${k}"
done
echo ALL_FINETUNE_DONE
