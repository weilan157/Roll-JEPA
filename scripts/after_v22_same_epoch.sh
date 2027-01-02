#!/usr/bin/env bash
# V2.2 follow-up: wait for the multi-seed evaluation watcher, then evaluate the
# four missing same-epoch checkpoints for the 2x2 decoupling control and build
# the same-epoch analysis. No training runs concurrently.
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

LOG_DIR="experiments/robotwin_v2/runs/logs"
V22_DIR="experiments/robotwin_v2/results/mini_ablations/v22"
DETAILED_DIR="$V22_DIR/detailed"
EPOCH_DIR="$V22_DIR/detailed_same_epoch"
SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
mkdir -p "$EPOCH_DIR"

while ! grep -q V22_SEEDS_EVAL_DONE "$LOG_DIR/v22_after_seeds.out" 2>/dev/null; do
  sleep 20
done

echo "=== copy best-checkpoint JSONs that coincide with epoch 1 / epoch 3 ==="
cp -f "$DETAILED_DIR/B2_causal_relarm_no_language.json" \
  "$EPOCH_DIR/B2_causal_relarm_no_language__ep1.json"
cp -f "$DETAILED_DIR/B3L_causal_split_weighted_no_language.json" \
  "$EPOCH_DIR/B3L_causal_split_weighted_no_language__ep1.json"
cp -f "$DETAILED_DIR/B2G_causal_relarm_grouped_no_language.json" \
  "$EPOCH_DIR/B2G_causal_relarm_grouped_no_language__ep3.json"
cp -f "$DETAILED_DIR/B3_causal_split_no_language.json" \
  "$EPOCH_DIR/B3_causal_split_no_language__ep3.json"

echo "=== evaluate missing same-epoch checkpoints (4 parallel workers, one checkpoint each) ==="
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants B2G_causal_relarm_grouped_no_language \
  --checkpoint_epoch 1 --save_dir "$SAVE_DIR" --splits val blind --device cuda \
  --batch_size 8 --num_workers 2 --output_dir "$EPOCH_DIR" \
  > "$LOG_DIR/v22_eval_epoch1_B2G.log" 2>&1 &
P1=$!
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants B3_causal_split_no_language \
  --checkpoint_epoch 1 --save_dir "$SAVE_DIR" --splits val blind --device cuda \
  --batch_size 8 --num_workers 2 --output_dir "$EPOCH_DIR" \
  > "$LOG_DIR/v22_eval_epoch1_B3.log" 2>&1 &
P2=$!
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants B2_causal_relarm_no_language \
  --checkpoint_epoch 3 --save_dir "$SAVE_DIR" --splits val blind --device cuda \
  --batch_size 8 --num_workers 2 --output_dir "$EPOCH_DIR" \
  > "$LOG_DIR/v22_eval_epoch3_B2.log" 2>&1 &
P3=$!
.venv/bin/python -u -m experiments.robotwin_v2.detailed_eval \
  --variants B3L_causal_split_weighted_no_language \
  --checkpoint_epoch 3 --save_dir "$SAVE_DIR" --splits val blind --device cuda \
  --batch_size 8 --num_workers 2 --output_dir "$EPOCH_DIR" \
  > "$LOG_DIR/v22_eval_epoch3_B3L.log" 2>&1 &
P4=$!
wait "$P1" "$P2" "$P3" "$P4"

echo "=== same-epoch analysis ==="
.venv/bin/python -m experiments.robotwin_v2.v22_same_epoch \
  --detailed_dir "$DETAILED_DIR" --same_epoch_dir "$EPOCH_DIR" \
  --tables "$V22_DIR/same_epoch_tables.md" --output "$V22_DIR/same_epoch_analysis.json"

echo "=== rebuild merged all_variants.json ==="
.venv/bin/python - <<'PY'
import json
from pathlib import Path
base = Path("experiments/robotwin_v2/results/mini_ablations/v22")
for sub in ("detailed", "detailed_same_epoch"):
    directory = base / sub
    merged = {"variants": {}}
    for path in sorted(directory.glob("*.json")):
        if path.name == "all_variants.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        merged["variants"][path.stem] = payload
    (directory / "all_variants.json").write_text(
        json.dumps(merged, indent=2) + "\n", encoding="utf-8"
    )
    print(f"rebuilt {directory / 'all_variants.json'} with {len(merged['variants'])} variants")
PY
echo "V22_SAME_EPOCH_DONE"
