#!/usr/bin/env bash
# V2.1 P1 A2: evaluate qpos-state runs against P0/P1 detailed anchors.
# Usage: bash scripts/collect_v22_qpos.sh [run_name ...]
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
P1_DIR="experiments/robotwin_v2/results/mini_ablations/v21/p1"
OUT_DIR="$P1_DIR/qpos"
mkdir -p "$OUT_DIR/detailed"

if [ "$#" -gt 0 ]; then
  RUNS=("$@")
else
  RUNS=(full_v2_prev_action_qpos full_v2_prev_action_no_language_qpos)
fi

echo "=== standalone val/blind eval for A2 runs ==="
for run in "${RUNS[@]}"; do
  for split in val blind; do
    .venv/bin/python -m experiments.robotwin_v2.eval_v2 \
      --checkpoint "$SAVE_DIR/$run/best.pt" --split "$split" \
      --output "$OUT_DIR/${run}_${split}.json"
  done
done

echo "=== detailed eval: reuse unchanged P0/P1 anchors + evaluate A2 runs ==="
for anchor in full_v2 no_language full_v2_prev_action full_v2_prev_action_no_language; do
  cp -f "$P1_DIR/detailed/${anchor}.json" "$OUT_DIR/detailed/${anchor}.json"
done
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants "${RUNS[@]}" --splits val blind --batch_size 8 --num_workers 4 \
  --output_dir "$OUT_DIR/detailed"
.venv/bin/python -m experiments.robotwin_v2.summarize_v21 \
  --variants full_v2 no_language full_v2_prev_action full_v2_prev_action_no_language "${RUNS[@]}" \
  --input_dir "$OUT_DIR/detailed" --output_dir "$OUT_DIR" \
  --title "V2.1 P1 A2 measured-qpos state detailed evaluation"

echo "=== causal qpos-state probe (correct / mean / shuffled) ==="
.venv/bin/python -u -m experiments.robotwin_v2.qpos_state_probe \
  --variants "${RUNS[@]}" --splits val blind --batch_size 8 --num_workers 4 \
  --output "$OUT_DIR/qpos_state_probe.json"

echo "V22_QPOS_EVAL_DONE"
