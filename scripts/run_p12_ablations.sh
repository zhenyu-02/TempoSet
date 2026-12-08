#!/usr/bin/env bash
set -euo pipefail

# Reproduce the 5 controlled 3-seed causal ablations on P12 Split 1.
DATA_PATH="${1:-data/P12data.zip}"
DEVICE="${2:-cuda}"
OUT_ROOT="${3:-runs/p12_ablations}"

run_abl() {
  local NAME="$1"
  shift
  echo "=== Running Ablation: ${NAME} (Split 1, seeds 42 43 44) ==="
  python scripts/train.py \
    --data "${DATA_PATH}" \
    --download \
    --split-id 1 \
    --seeds 42 43 44 \
    --device "${DEVICE}" \
    --output "${OUT_ROOT}/${NAME}" \
    "$@"
}

run_abl "no_seq"       --no-use-seq
run_abl "no_pair"      --no-use-pair
run_abl "no_stat"      --no-use-stat
run_abl "no_jepa"      --no-use-jepa
run_abl "no_miss_gate" --no-use-miss-gate
