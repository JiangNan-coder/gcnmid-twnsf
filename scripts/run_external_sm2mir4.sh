#!/usr/bin/env bash
set -e
SETTING=$1   # external_leave_mirna_out | external_leave_sm_out | external_lopo | external_5fold_test_resampling
SEED=$2
TWNSF=$3

python -m src.splits.run_split --dataset SM2miR4 --setting "$SETTING" \
  --train_union SM2miR1,SM2miR2,SM2miR3 --seed "$SEED"
python -m src.train.run --dataset SM2miR4 --setting "$SETTING" \
  --train_union SM2miR1,SM2miR2,SM2miR3 --seed "$SEED" --twnsf "$TWNSF" \
  --config configs/sm2mir4_external.yaml