#!/usr/bin/env bash
# Run V2.1 P0 diagnostics after the uninterrupted full_v2 rerun has finished.
# Assumes checkpoints/robotwin_v2/mini_ablations/full_v2/best.pt is the clean run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RESULT_DIR="experiments/robotwin_v2/results/mini_ablations"
V21_DIR="$RESULT_DIR/v21"
mkdir -p "$V21_DIR" "$RESULT_DIR/legacy_resumed_full_v2"

echo "=== archive clean full_v2 logs and remove stale full_v2 eval JSONs ==="
cp -f experiments/robotwin_v2/runs/logs/full_v2_clean.log "$RESULT_DIR/train_logs/full_v2.txt"
cp -f checkpoints/robotwin_v2/mini_ablations/full_v2/metrics.jsonl "$RESULT_DIR/training_metrics/full_v2.jsonl"
rm -f "$RESULT_DIR/full_v2_val.json" "$RESULT_DIR/full_v2_blind.json"

echo "=== refresh ablation table for clean full_v2; reuse unchanged variant evals ==="
REUSE_EVAL=1 bash scripts/collect_robotwin_v2_mini_results.sh

echo "=== detailed val+blind metrics: prefix/exec16/arms/gripper events/episode weighting ==="
.venv/bin/python -m experiments.robotwin_v2.detailed_eval \
  --variants full_v2 no_jepa no_next_action no_language frozen_backbones \
  --splits val blind --batch_size 8 --num_workers 4
.venv/bin/python -m experiments.robotwin_v2.summarize_v21
.venv/bin/python -m experiments.robotwin_v2.time_aligned_baselines \
  --config experiments/robotwin_v2/configs/robotwin_v2_mini.yaml --splits val blind

echo "=== language sensitivity probe (all five checkpoints) ==="
.venv/bin/python -m experiments.robotwin_v2.language_sensitivity \
  --variants full_v2 no_jepa no_next_action no_language frozen_backbones \
  --split val --batch_size 8 --num_workers 4
.venv/bin/python -m experiments.robotwin_v2.plot_language_attention --variant full_v2

echo "=== JEPA action-conditioning / scene-robot split probe ==="
.venv/bin/python -m experiments.robotwin_v2.jepa_action_probe \
  --variants full_v2 no_next_action no_language frozen_backbones \
  --split val --batch_size 8 --num_workers 4
for variant in no_next_action no_language frozen_backbones; do
  .venv/bin/python -m experiments.robotwin_v2.jepa_identity_probe \
    --checkpoint "checkpoints/robotwin_v2/mini_ablations/$variant/best.pt" \
    --split val --device cuda \
    --output "experiments/robotwin_v2/results/mini_ablations/v21/jepa_identity_${variant}.json"
done

echo "=== gradient cosine diagnostic (full_v2) ==="
.venv/bin/python -m experiments.robotwin_v2.gradient_conflict_probe \
  --variant full_v2 --split val --batch_size 4 --num_workers 2 --max_batches 24

echo "V21_P0_DIAGNOSTICS_DONE"
date
