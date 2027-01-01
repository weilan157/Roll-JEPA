#!/usr/bin/env bash
# V2.1 P1 A1: evaluate the two history-input runs and run the history probe.
# Uses the clean full_v2 / no_language detailed JSONs from P0 as anchors.
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
P0_DIR="experiments/robotwin_v2/results/mini_ablations/v21"
OUT_DIR="$P0_DIR/p1"
mkdir -p "$OUT_DIR/detailed"

RUNS=(full_v2_prev_action full_v2_prev_action_no_language)

echo "=== standalone val/blind eval for A1 runs ==="
for run in "${RUNS[@]}"; do
  for split in val blind; do
    .venv/bin/python -m experiments.robotwin_v2.eval_v2 \
      --checkpoint "$SAVE_DIR/$run/best.pt" --split "$split" \
      --output "$OUT_DIR/${run}_${split}.json"
  done
done

echo "=== detailed eval: reuse unchanged P0 anchor JSONs + evaluate A1 runs ==="
cp -f "$P0_DIR/detailed/full_v2.json" "$OUT_DIR/detailed/full_v2.json"
cp -f "$P0_DIR/detailed/no_language.json" "$OUT_DIR/detailed/no_language.json"
.venv/bin/python -m experiments.robotwin_v2.detailed_eval \
  --variants "${RUNS[@]}" --splits val blind --batch_size 8 --num_workers 4 \
  --output_dir "$OUT_DIR/detailed"
.venv/bin/python -m experiments.robotwin_v2.summarize_v21 \
  --variants full_v2 no_language "${RUNS[@]}" \
  --input_dir "$OUT_DIR/detailed" --output_dir "$OUT_DIR" \
  --title "V2.1 P1 A1 action-history detailed evaluation"

echo "=== causal history probe (teacher-forced / no-history / shuffled) ==="
.venv/bin/python -m experiments.robotwin_v2.action_history_probe \
  --variants "${RUNS[@]}" --splits val blind --batch_size 8 --num_workers 4 \
  --output "$OUT_DIR/action_history_probe.json"

echo "V21_P1_HISTORY_EVAL_DONE"
