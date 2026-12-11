#!/usr/bin/env bash
set -euo pipefail

# Reproduce the 6 controlled 3-seed module ablations on default TempoSet (P12 Split 1, Table 3).
DATA_PATH="${1:-data/P12data.zip}"
DEVICE="${2:-cuda}"
OUT_ROOT="${3:-runs/p12_ablations}"

run_abl() {
  local NAME="$1"
  shift
  echo "=== Running Ablation: ${NAME} (Split 1, seeds 42 43 44) ==="
  PYTHONPATH=. python scripts/train.py \
    --dataset p12 \
    --data "${DATA_PATH}" \
    --download \
    --split-id 1 \
    --seeds 42 43 44 \
    --device "${DEVICE}" \
    --output "${OUT_ROOT}/${NAME}" \
    "$@"
}

run_abl "no_miss_head" --no-use-miss-head
run_abl "no_stat"      --no-use-stat
run_abl "no_pair"      --no-use-pair
run_abl "no_set_attn"  --no-use-set-attn
run_abl "no_pma"       --no-use-pma
run_abl "no_seq"       --no-use-seq
