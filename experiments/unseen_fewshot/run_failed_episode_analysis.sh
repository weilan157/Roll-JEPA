#!/usr/bin/env bash
# Experiment 3d: failure-episode visual/action error analysis (a sample of
# failing episodes from adapter-only 25-task runs) vs frozen baseline on the
# same task/episode (which is also a failure).
set -euo pipefail
cd /home/weiqi/Roll-JEPA
export LIBERO_HOME=/home/weiqi/datasets/roll-jepa/LIBERO-master
export LIBERO_CONFIG_PATH=/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224/libero_config
export PYTHONPATH=/home/weiqi/Roll-JEPA:$LIBERO_HOME:/home/weiqi/datasets/roll-jepa/libero_dataset_hdf5_224
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CASES=(
"KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet:0"
"KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet:2"
"STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy:0"
"LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket:2"
)
for c in "${CASES[@]}"; do
  t="${c%%:*}"; ep="${c##*:}"
  demo="experiments/unseen_fewshot/data/libero90_25tasks/libero_90_hdf5_224/$t/demo_clean/data"
  python -u experiments/unseen_fewshot/eval_failed_episodes.py \
    --task_name "$t" \
    --config "experiments/unseen_fewshot/runs/k5_25t_only_adapter__${t}__s8/config_finetune.yaml" \
    --checkpoint "experiments/unseen_fewshot/runs/k5_25t_only_adapter__${t}__s8/checkpoint_finetune_epoch_3.pt" \
    --demo_dir "$demo" --episode "$ep" \
    --out "experiments/unseen_fewshot/analysis/fail_adapter_${t}_ep${ep}.json"
  python -u experiments/unseen_fewshot/eval_failed_episodes.py \
    --task_name "$t" \
    --config experiments/unseen_fewshot/runs/frozen_baseline_41row/config_finetune.yaml \
    --checkpoint experiments/unseen_fewshot/runs/frozen_baseline_41row/checkpoint_frozen_baseline.pt \
    --demo_dir "$demo" --episode "$ep" \
    --out "experiments/unseen_fewshot/analysis/fail_frozen_${t}_ep${ep}.json"
done
echo FAILED_EPISODE_ANALYSIS_DONE
