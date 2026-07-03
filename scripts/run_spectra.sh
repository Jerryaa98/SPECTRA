#!/bin/bash
# Run SPECTRA (adapter + subspace replay + transductive OT) on one dataset.
# Usage: bash scripts/run_spectra.sh [Ny|FSC|LBS] [seed]
set -e
DATASET=${1:-Ny}
SEED=${2:-0}
QUERY=100; [ "$DATASET" = "FSC" ] && QUERY=200

python train.py \
  --dataset "$DATASET" --model_name spectra \
  --n_epochs 3 --query "$QUERY" --train_batch_size 16 --test_batch_size 200 \
  --session 5 --seed "$SEED" --cuda 0 --do_logging \
  --adapter_expansion 3 \
  --subspace_replay --replay_per_class 20 --replay_weight 1.0 --replay_rank 3 --replay_mode subspace \
  --ot_em_iters 3 --ot_reg 0.1 --ot_sinkhorn_iters 20
