#!/bin/bash
# E1 (Reviewer #3, points 2-4): AdaGauss reproduced vs AdaGauss+ with the same code, seeds and GPU.
# Each seed runs both methods back to back, so accuracy is paired by seed and the timing / peak-memory
# profile (group "profile" in raw_log) is measured under identical conditions. Run nothing else on the GPU.
#
#   SETTINGS="cifar-10x10 cifar-20x5" SEEDS="1 2 3 4 5" GPU=0 bash scripts/revision/e1_paired.sh

SETTINGS=${SETTINGS:-"cifar-10x10 cifar-20x5 tiny-10x20 tiny-20x10 imagenet-10x10 imagenet-20x5"}
SEEDS=${SEEDS:-"1 2 3 4 5"}
DIR=$(dirname "$0")

for SETTING in $SETTINGS
do
  for SEED in $SEEDS
  do
    for METHOD in adagauss-plus adagauss
    do
      SETTING=$SETTING METHOD=$METHOD SEEDS=$SEED EXTRA="--save-class-stats $EXTRA" bash $DIR/run.sh
    done
  done
done
