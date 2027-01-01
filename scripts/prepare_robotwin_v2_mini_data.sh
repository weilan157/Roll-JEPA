#!/usr/bin/env bash
# Rebuild the Roll-JEPA V2 mini-benchmark caches from the already-downloaded
# clean subset tasks.  Archives remain at data/robotwin_v2_archives.
#
# Prerequisite (downloads ~13 GB subset + ~10 GB blind archives):
#   .venv/bin/python -m benchmarks.robotwin.download \
#     --config experiments/robotwin_v2/configs/robotwin_v2_subset.yaml \
#     --archives data/robotwin_v2_archives \
#     --tasks click_bell handover_block place_a2b_left turn_switch
#   .venv/bin/python -m benchmarks.robotwin.download \
#     --config experiments/robotwin_v2/configs/robotwin_v2_blind.yaml \
#     --archives data/robotwin_v2_archives \
#     --tasks click_alarmclock handover_mic place_a2b_right
#
# This script prepares:
#   data/robotwin_v2_cache_train  (148 episodes / 21,785 frames; train-only stats)
#   data/robotwin_v2_cache_val    (48 episodes / 3,280 frames; own stats for meta check)
#   data/robotwin_v2_cache_blind  (149 episodes / 19,832 frames, if blind data exists)
# The policy always uses the training-split normalization bounds; the val/blind
# cache stats are used only by the legacy dataset's cache/meta consistency check.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SUBSET="data/robotwin_v2_subset"
for task in click_bell handover_block place_a2b_left turn_switch; do
  if [ ! -d "$SUBSET/$task/demo_clean/data" ]; then
    echo "Missing subset task: $SUBSET/$task/demo_clean/data" >&2
    exit 1
  fi
done
mkdir -p data/robotwin_v2_train data/robotwin_v2_val
for task in click_bell handover_block place_a2b_left; do
  ln -sfn "$ROOT/$SUBSET/$task" "data/robotwin_v2_train/$task"
done
ln -sfn "$ROOT/$SUBSET/turn_switch" "data/robotwin_v2_val/turn_switch"

echo "=== prepare train split ==="
.venv/bin/python -u -m benchmarks.robotwin.prepare \
  --config experiments/robotwin_v2/configs/robotwin_v2_mini.yaml

echo "=== prepare validation split ==="
.venv/bin/python - <<'PY'
from pathlib import Path
from omegaconf import OmegaConf

base = OmegaConf.load("experiments/robotwin_v2/configs/robotwin_v2_mini.yaml")
config = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
config.dataset.dataset_dir = "data/robotwin_v2_val"
config.dataset.index_path = "data/robotwin_v2_cache_val/episodes.json"
config.dataset.vectors_path = "data/robotwin_v2_cache_val/action_state.f32"
config.dataset.norm_stats_path = "data/robotwin_v2_cache_val/robotwin_stats.json"
OmegaConf.save(config, "/tmp/rolljepa_v2_prepare_val.yaml")
PY
.venv/bin/python -u -m benchmarks.robotwin.prepare \
  --config /tmp/rolljepa_v2_prepare_val.yaml

if [ -d data/robotwin_v2_blind/click_alarmclock/demo_clean/data ]; then
  echo "=== prepare blind split ==="
  .venv/bin/python -u -m benchmarks.robotwin.prepare \
    --config experiments/robotwin_v2/configs/robotwin_v2_blind.yaml
else
  echo "Blind data not found; skipping blind cache."
fi
echo "Mini-benchmark caches prepared."
