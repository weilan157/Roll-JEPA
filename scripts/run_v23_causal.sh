#!/usr/bin/env bash
# V2.1 P1.5: causal raw-frame protocol runs (B0..B4).
# Usage: bash scripts/run_v23_causal.sh [run_name ...]
# Existing complete best.pt checkpoints are skipped unless FORCE=1.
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
  RUNS=(B0_causal_no_language B1_causal_qpos_no_language B2_causal_relarm_no_language B3_causal_split_no_language B4_causal_event_no_language)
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
  echo "=== train $run ==="
  .venv/bin/python -u -m experiments.robotwin_v2.train_v2 \
    --config "$config" \
    --run_name "$run" \
    --save_dir "$SAVE_DIR" \
    2>&1 | tee "$LOG_DIR/$run.log"
done
echo "V23_CAUSAL_TRAIN_DONE"
