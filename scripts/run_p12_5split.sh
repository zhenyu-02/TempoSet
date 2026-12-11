#!/usr/bin/env bash
set -euo pipefail

# Reproduce official PhysioNet 2012 5-split benchmark (Splits 1-5 x 3 seeds = 15 runs).
# Training time varies with hardware and validation-selected early stopping.
DATA_PATH="${1:-data/P12data.zip}"
DEVICE="${2:-cuda}"
OUT_ROOT="${3:-runs/p12_5split}"

for SPLIT in 1 2 3 4 5; do
  echo "=== Running P12 Official Split ${SPLIT} (seeds 42 43 44) ==="
  PYTHONPATH=. python scripts/train.py \
    --dataset p12 \
    --data "${DATA_PATH}" \
    --download \
    --split-id "${SPLIT}" \
    --seeds 42 43 44 \
    --device "${DEVICE}" \
    --config configs/p12_default.json \
    --output "${OUT_ROOT}/split${SPLIT}"
done
