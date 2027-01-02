#!/usr/bin/env bash
# V2.2 P1.2: decouple independent gripper head from gripper loss weighting.
#   B2-G = shared head + grouped loss (gripper_lambda=1.0)
#   B3-L = independent head + B2-equivalent weighted loss (gripper weight 0.2)
# Seed 8, raw causal protocol, 3 epochs, same budget as B0-B4.
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
LOG_DIR="experiments/robotwin_v2/runs/logs"
mkdir -p "$LOG_DIR"

if [ "$#" -gt 0 ]; then
  RUNS=("$@")
else
  RUNS=(B2G_causal_relarm_grouped_no_language B3L_causal_split_weighted_no_language)
fi

for run in "${RUNS[@]}"; do
  config="experiments/robotwin_v2/configs/ablations/${run}.yaml"
  if [ ! -f "$config" ]; then
    echo "Missing config: $config" >&2
    exit 1
  fi
  if [ -f "$SAVE_DIR/$run/best.pt" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "=== skip $run (best.pt exists; set FORCE=1 to retrain) ==="
    continue
  fi
  echo "=== train $run (seed 8) ==="
  .venv/bin/python -u -m experiments.robotwin_v2.train_v2 \
    --config "$config" \
    --run_name "$run" \
    --save_dir "$SAVE_DIR" \
    --seed 8 \
    2>&1 | tee "$LOG_DIR/$run.log"
done
echo "V22_DECOUPLE_TRAIN_DONE"
