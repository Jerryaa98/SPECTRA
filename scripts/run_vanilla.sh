#!/bin/bash
# Reproduce the vanilla TAPE baseline (all SPECTRA components off).
# Usage: bash scripts/run_vanilla.sh [Ny|FSC|LBS] [seed]
set -e
DATASET=${1:-Ny}
SEED=${2:-0}
QUERY=100; [ "$DATASET" = "FSC" ] && QUERY=200

python train.py \
  --dataset "$DATASET" --model_name vanilla \
  --n_epochs 3 --query "$QUERY" --train_batch_size 16 --test_batch_size 200 \
  --session 5 --seed "$SEED" --cuda 0 --do_logging
