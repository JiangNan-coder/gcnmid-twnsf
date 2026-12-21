#!/usr/bin/env bash
set -e
DATASET=$1
SETTING=$2   # loocv | 5fold | leave_mirna_out | leave_sm_out
SEED=$3
TWNSF=$4     # yes | no

python -m src.splits.run_split --dataset "$DATASET" --setting "$SETTING" --seed "$SEED"
python -m src.train.run --dataset "$DATASET" --setting "$SETTING" \
  --seed "$SEED" --twnsf "$TWNSF" --config "configs/${DATASET}_${SETTING}.yaml"