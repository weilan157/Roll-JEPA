#!/usr/bin/env bash
# Wait for V2.2 multi-seed training to finish, then run detailed evaluation in
# three parallel workers (no training running), copy logs/metrics, and run
# paired-bootstrap + seed tables.
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LOG_DIR="experiments/robotwin_v2/runs/logs"
V22_DIR="experiments/robotwin_v2/results/mini_ablations/v22"
DETAILED_DIR="$V22_DIR/detailed"
SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
mkdir -p "$DETAILED_DIR" "$V22_DIR/train_logs" "$V22_DIR/training_metrics"

while ! grep -q V22_SEEDS_TRAIN_DONE "$LOG_DIR/v22_seeds_batch.out" 2>/dev/null; do
  sleep 20
done

SEED_RUNS=(
  B1_causal_qpos_no_language_seed17 B2_causal_relarm_no_language_seed17 B3_causal_split_no_language_seed17
  B1_causal_qpos_no_language_seed42 B2_causal_relarm_no_language_seed42 B3_causal_split_no_language_seed42
)
for run in "${SEED_RUNS[@]}"; do
  if [ -f "$SAVE_DIR/$run/metrics.jsonl" ]; then
    cp -f "$SAVE_DIR/$run/metrics.jsonl" "$V22_DIR/training_metrics/${run}.jsonl"
  fi
  if [ -f "$LOG_DIR/${run}.log" ]; then
    cp -f "$LOG_DIR/${run}.log" "$V22_DIR/train_logs/${run}.txt"
  fi
done

echo "=== seed detailed evals (3 parallel workers) ==="
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants B1_causal_qpos_no_language B2_causal_relarm_no_language B3_causal_split_no_language \
  --save_dir "$SAVE_DIR" --splits val blind --device cuda --batch_size 8 --num_workers 2 \
  --output_dir "$DETAILED_DIR" > "$LOG_DIR/v22_eval_seed8.log" 2>&1 &
P1=$!
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants B1_causal_qpos_no_language_seed17 B2_causal_relarm_no_language_seed17 B3_causal_split_no_language_seed17 \
  --save_dir "$SAVE_DIR" --splits val blind --device cuda --batch_size 8 --num_workers 2 \
  --output_dir "$DETAILED_DIR" > "$LOG_DIR/v22_eval_seed17.log" 2>&1 &
P2=$!
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants B1_causal_qpos_no_language_seed42 B2_causal_relarm_no_language_seed42 B3_causal_split_no_language_seed42 \
  --save_dir "$SAVE_DIR" --splits val blind --device cuda --batch_size 8 --num_workers 2 \
  --output_dir "$DETAILED_DIR" > "$LOG_DIR/v22_eval_seed42.log" 2>&1 &
P3=$!
wait "$P1" "$P2" "$P3"

echo "=== bootstrap + seed tables ==="
.venv/bin/python -m experiments.robotwin_v2.bootstrap_v22 \
  --detailed_dir "$DETAILED_DIR" --output "$V22_DIR/seed_analysis.json"
.venv/bin/python -m experiments.robotwin_v2.summarize_v22_seeds \
  --seed_analysis "$V22_DIR/seed_analysis.json" \
  --v22_metrics "$V22_DIR/training_metrics" \
  --p15_metrics "experiments/robotwin_v2/results/mini_ablations/training_metrics" \
  --output "$V22_DIR/seed_tables.md"
echo "V22_SEEDS_EVAL_DONE"
