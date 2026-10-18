#!/bin/bash
# E2 (Reviewer #3, points 1 and 6): full method vs w/o SL, paired by seed, for the intra- vs inter-task analysis.
# --sep-monitor makes the w/o SL run track the same separation statistics without adding a gradient, and
# logs the Eq. 6 approximation error; --save-class-stats saves class means / pooled covariances per task.
# Neither flag changes training, so the full-method runs reproduce the E1 AdaGauss+ runs exactly.
#
#   SETTINGS="cifar-10x10 tiny-10x20" SEEDS="1 2 3 4 5" GPU=0 bash scripts/revision/e2_separation.sh

SETTINGS=${SETTINGS:-"cifar-10x10"}
SEEDS=${SEEDS:-"1 2 3 4 5"}
DIR=$(dirname "$0")

for SETTING in $SETTINGS
do
  for SEED in $SEEDS
  do
    for METHOD in adagauss-plus wo-sl
    do
      SETTING=$SETTING METHOD=$METHOD SEEDS=$SEED TAG=-sepmon \
        EXTRA="--sep-monitor --save-class-stats $EXTRA" bash $DIR/run.sh
    done
  done
done
