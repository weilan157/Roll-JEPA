#!/usr/bin/env bash
# Train the 5 matched-budget Roll-JEPA V2 mini-benchmark variants.
# Usage:
#   scripts/run_robotwin_v2_mini_ablations.sh [variant ...]
# Existing runs with best.pt are skipped unless FORCE=1.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SAVE_DIR="${SAVE_DIR:-checkpoints/robotwin_v2/mini_ablations}"
LOG_DIR="experiments/robotwin_v2/runs/logs"
mkdir -p "$SAVE_DIR" "$LOG_DIR"

variants=("$@")
if [ "${#variants[@]}" -eq 0 ]; then
  variants=(full_v2 no_jepa no_next_action no_language frozen_backbones)
fi
for variant in "${variants[@]}"; do
  config="experiments/robotwin_v2/configs/ablations/${variant}.yaml"
  if [ ! -f "$config" ]; then
    echo "Missing ablation config: $config" >&2
    exit 1
  fi
  if [ -f "$SAVE_DIR/$variant/best.pt" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "=== skip $variant (best.pt exists; set FORCE=1 to retrain) ==="
    continue
  fi
  echo "=== train $variant ==="
  .venv/bin/python -u -m experiments.robotwin_v2.train_v2 \
    --config "$config" --run_name "$variant" --save_dir "$SAVE_DIR" \
    2>&1 | tee "$LOG_DIR/${variant}.log"
done
echo "All requested mini-benchmark runs finished."
