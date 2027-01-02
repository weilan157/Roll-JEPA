#!/usr/bin/env bash
# V2.1 P1.5: collect detailed evaluation, summaries and self-history rollout for B0..B4.
# Usage: bash scripts/collect_v23_causal.sh [variant ...]
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
P15_DIR="experiments/robotwin_v2/results/mini_ablations/v21/p15"
DETAILED_DIR="$P15_DIR/detailed"
mkdir -p "$DETAILED_DIR" experiments/robotwin_v2/results/mini_ablations/train_logs experiments/robotwin_v2/results/mini_ablations/training_metrics

if [ "$#" -gt 0 ]; then
  VARIANTS=("$@")
else
  VARIANTS=(B0_causal_no_language B1_causal_qpos_no_language B2_causal_relarm_no_language B3_causal_split_no_language B4_causal_event_no_language)
fi

for run in "${VARIANTS[@]}"; do
  if [ -f "$SAVE_DIR/$run/metrics.jsonl" ]; then
    cp -f "$SAVE_DIR/$run/metrics.jsonl" "experiments/robotwin_v2/results/mini_ablations/training_metrics/${run}.jsonl"
  fi
  if [ -f "experiments/robotwin_v2/runs/logs/${run}.log" ]; then
    cp -f "experiments/robotwin_v2/runs/logs/${run}.log" "experiments/robotwin_v2/results/mini_ablations/train_logs/${run}.txt"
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

echo "=== detailed eval: ${PRESENT[*]} ==="
.venv/bin/python -m experiments.robotwin_v2.detailed_eval \
  --variants "${PRESENT[@]}" \
  --save_dir "$SAVE_DIR" \
  --splits val blind \
  --device cuda \
  --batch_size 8 \
  --num_workers 2 \
  --output_dir "$DETAILED_DIR"

echo "=== summarize detailed ==="
.venv/bin/python -m experiments.robotwin_v2.summarize_v21 \
  --input_dir "$DETAILED_DIR" \
  --output_dir "$P15_DIR" \
  --variants "${PRESENT[@]}" \
  --title "V2.1 P1.5 causal protocol detailed evaluation"

echo "=== self-history rollout (causal variants) ==="
SH_VARIANTS=(B0_causal_no_language B2_causal_relarm_no_language B3_causal_split_no_language B4_causal_event_no_language)
SH_PRESENT=()
for run in "${SH_VARIANTS[@]}"; do
  if [ -f "$SAVE_DIR/$run/best.pt" ]; then SH_PRESENT+=("$run"); fi
done
.venv/bin/python -u -m experiments.robotwin_v2.self_history_rollout_probe \
  --variants "${SH_PRESENT[@]}" \
  --save_dir "$SAVE_DIR" \
  --splits val blind \
  --device cuda \
  --batch_size 8 \
  --output "$P15_DIR/self_history_rollout_causal.json"

echo "=== P1.5 tables ==="
.venv/bin/python -m experiments.robotwin_v2.summarize_p15

echo "V23_CAUSAL_COLLECT_DONE"
