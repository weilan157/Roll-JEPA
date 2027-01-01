#!/usr/bin/env bash
# Collect ablation logs/metrics into tracked results and regenerate evals/charts.
# full_v2's clean combined log is curated separately (see results/mini_ablations/
# train_logs/full_v2.txt); its metrics are refreshed here.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SAVE_DIR="${SAVE_DIR:-checkpoints/robotwin_v2/mini_ablations}"
LOG_DIR="experiments/robotwin_v2/runs/logs"
RESULT_DIR="experiments/robotwin_v2/results/mini_ablations"
mkdir -p "$RESULT_DIR/train_logs" "$RESULT_DIR/training_metrics"

for variant in full_v2 no_jepa no_next_action no_language frozen_backbones; do
  if [ -f "$SAVE_DIR/$variant/metrics.jsonl" ]; then
    cp -f "$SAVE_DIR/$variant/metrics.jsonl" "$RESULT_DIR/training_metrics/${variant}.jsonl"
  fi
  if [ "$variant" != "full_v2" ] && [ -f "$LOG_DIR/${variant}.log" ]; then
    cp -f "$LOG_DIR/${variant}.log" "$RESULT_DIR/train_logs/${variant}.txt"
  fi
done

SUMMARIZE_ARGS=(
  --variants full_v2 no_jepa no_next_action no_language frozen_backbones
  --save_dir "$SAVE_DIR" --output_dir "$RESULT_DIR" --splits val blind
)
if [ "${REUSE_EVAL:-0}" = "1" ]; then
  SUMMARIZE_ARGS+=(--reuse_existing)
fi
.venv/bin/python -m experiments.robotwin_v2.summarize_mini_ablations "${SUMMARIZE_ARGS[@]}"
.venv/bin/python -m experiments.robotwin_v2.offline_baselines \
  --config experiments/robotwin_v2/configs/robotwin_v2_mini.yaml \
  --splits val blind --output "$RESULT_DIR/offline_baselines.json"
.venv/bin/python -m experiments.robotwin_v2.jepa_identity_probe \
  --checkpoint "$SAVE_DIR/full_v2/best.pt" --split val --device cuda \
  --output "$RESULT_DIR/jepa_identity_diagnostic.json"
.venv/bin/python -m experiments.robotwin_v2.plot_mini_ablations \
  --suite "$RESULT_DIR/suite.json" --output_dir "$RESULT_DIR"
echo "Collected mini-benchmark results under $RESULT_DIR"
