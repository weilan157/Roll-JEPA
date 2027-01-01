#!/usr/bin/env bash
# Train the 5 matched-budget Roll-JEPA V2 mini-benchmark variants.
# Usage:
#   scripts/run_robotwin_v2_mini_ablations.sh [variant ...]
# Completed runs (final checkpoint + best.pt) are skipped unless FORCE=1.
# A transient CUDA failure is retried up to 3 times from the latest epoch
# checkpoint; optimizer momentum is rebuilt for the resumed stage.
set -uo pipefail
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
  run_dir="$SAVE_DIR/$variant"
  log="$LOG_DIR/${variant}.log"
  if [ -f "$run_dir/checkpoint_epoch_3.pt" ] && [ -f "$run_dir/best.pt" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "=== skip $variant (final checkpoint and best.pt exist; set FORCE=1 to retrain) ==="
    continue
  fi
  completed=0
  for attempt in 1 2 3; do
    args=()
    if [ "$attempt" -eq 1 ]; then
      : > "$log"
    else
      latest="$(ls -1 "$run_dir"/checkpoint_epoch_*.pt 2>/dev/null | sort -V | tail -1 || true)"
      if [ -n "$latest" ]; then
        args=(--resume "$latest")
        echo "=== retry $variant attempt $attempt from $latest ===" | tee -a "$log"
      else
        echo "=== retry $variant attempt $attempt from scratch (no checkpoint) ===" | tee -a "$log"
      fi
    fi
    echo "=== train $variant attempt $attempt ==="
    .venv/bin/python -u -m experiments.robotwin_v2.train_v2 \
      --config "$config" --run_name "$variant" --save_dir "$SAVE_DIR" \
      "${args[@]}" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -eq 0 ] && [ -f "$run_dir/checkpoint_epoch_3.pt" ] && [ -f "$run_dir/best.pt" ]; then
      echo "=== completed $variant on attempt $attempt ==="
      completed=1
      break
    fi
    echo "=== $variant attempt $attempt failed (rc=$rc) ===" | tee -a "$log"
    sleep 10
  done
  if [ "$completed" -ne 1 ]; then
    echo "Variant $variant failed after 3 attempts" >&2
    exit 1
  fi
done
echo "All requested mini-benchmark runs finished."
