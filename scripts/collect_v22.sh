#!/usr/bin/env bash
# V2.2 P1: collect detailed evaluation + multi-seed/bootstrap analysis.
# Usage: bash scripts/collect_v22.sh [variant ...]
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
V22_DIR="experiments/robotwin_v2/results/mini_ablations/v22"
DETAILED_DIR="$V22_DIR/detailed"
mkdir -p "$DETAILED_DIR" "$V22_DIR/train_logs" "$V22_DIR/training_metrics"

if [ "$#" -gt 0 ]; then
  VARIANTS=("$@")
else
  VARIANTS=(B1_causal_qpos_no_language B2_causal_relarm_no_language B3_causal_split_no_language B2G_causal_relarm_grouped_no_language B3L_causal_split_weighted_no_language B1_causal_qpos_no_language_seed17 B2_causal_relarm_no_language_seed17 B3_causal_split_no_language_seed17 B1_causal_qpos_no_language_seed42 B2_causal_relarm_no_language_seed42 B3_causal_split_no_language_seed42)
fi

for run in "${VARIANTS[@]}"; do
  if [ -f "$SAVE_DIR/$run/metrics.jsonl" ]; then
    cp -f "$SAVE_DIR/$run/metrics.jsonl" "$V22_DIR/training_metrics/${run}.jsonl"
  fi
  if [ -f "experiments/robotwin_v2/runs/logs/${run}.log" ]; then
    cp -f "experiments/robotwin_v2/runs/logs/${run}.log" "$V22_DIR/train_logs/${run}.txt"
  fi
  if [ -f "experiments/robotwin_v2/runs/logs/${run}_resume.log" ]; then
    cat "experiments/robotwin_v2/runs/logs/${run}.log" "experiments/robotwin_v2/runs/logs/${run}_resume.log" > "$V22_DIR/train_logs/${run}.txt"
  fi
done

PRESENT=()
for run in "${VARIANTS[@]}"; do
  if [ -f "$SAVE_DIR/$run/best.pt" ]; then
    PRESENT+=("$run")
  else
    echo "[collect] skip $run (no checkpoint)"
  fi
done
if [ "${#PRESENT[@]}" -eq 0 ]; then
  echo "No checkpoints found" >&2
  exit 1
fi

echo "=== V2.2 detailed eval: ${PRESENT[*]} ==="
.venv/bin/python -m experiments.robotwin_v2.detailed_eval \
  --variants "${PRESENT[@]}" \
  --save_dir "$SAVE_DIR" \
  --splits val blind \
  --device cuda \
  --batch_size 8 \
  --num_workers 2 \
  --output_dir "$DETAILED_DIR"

echo "=== multi-seed / bootstrap ==="
.venv/bin/python -m experiments.robotwin_v2.bootstrap_v22 \
  --detailed_dir "$DETAILED_DIR" \
  --output "$V22_DIR/seed_analysis.json" \
  --bootstrap_seed 0

.venv/bin/python -m experiments.robotwin_v2.summarize_v22_seeds \
  --seed_analysis "$V22_DIR/seed_analysis.json" \
  --v22_metrics "$V22_DIR/training_metrics" \
  --p15_metrics "experiments/robotwin_v2/results/mini_ablations/training_metrics" \
  --output "$V22_DIR/seed_tables.md"

echo "V22_COLLECT_DONE"
