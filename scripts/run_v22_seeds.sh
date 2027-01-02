#!/usr/bin/env bash
# V2.2 P1.1: multi-seed recheck of B1 (absolute), B2 (relative arm), B3
# (relative arm + independent gripper head) at seeds 17 and 42 (seed 8 is the
# existing main result).  Raw causal protocol, no_language, 3 epochs.
# Usage: bash scripts/run_v22_seeds.sh [17|42|17,42]
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SAVE_DIR="checkpoints/robotwin_v2/mini_ablations"
LOG_DIR="experiments/robotwin_v2/runs/logs"
mkdir -p "$LOG_DIR"

WANT="${1:-17,42}"

train_one() {
  local run="$1" config_name="$2" seed="$3"
  local config="experiments/robotwin_v2/configs/ablations/${config_name}"
  if [ ! -f "$config" ]; then
    echo "Missing config: $config" >&2
    exit 1
  fi
  if [ -f "$SAVE_DIR/$run/best.pt" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "=== skip $run (best.pt exists; set FORCE=1 to retrain) ==="
    return
  fi
  echo "=== train $run (seed $seed) ==="
  .venv/bin/python -u -m experiments.robotwin_v2.train_v2 \
    --config "$config" \
    --run_name "$run" \
    --save_dir "$SAVE_DIR" \
    --seed "$seed" \
    2>&1 | tee "$LOG_DIR/$run.log"
}

for seed in 17 42; do
  case ",$WANT," in
    *,"$seed",*) ;;
    *) continue ;;
  esac
  train_one "B1_causal_qpos_no_language_seed${seed}" "B1_causal_qpos_no_language.yaml" "$seed"
  train_one "B2_causal_relarm_no_language_seed${seed}" "B2_causal_relarm_no_language.yaml" "$seed"
  train_one "B3_causal_split_no_language_seed${seed}" "B3_causal_split_no_language.yaml" "$seed"
done
echo "V22_SEEDS_TRAIN_DONE"
