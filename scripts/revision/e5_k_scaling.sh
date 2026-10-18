#!/bin/bash
# E5 (Reviewer #3, point 4): cost of the pseudo-prototypes as k and the number of old classes grow.
# Timing-only runs: few epochs and no diagnostics, so the accuracies are meaningless. The per-epoch time
# (backbone/epoch_time_s) at each task gives the scaling with the number of old classes; the T=20 split
# reaches 95 old classes. The AdaGauss run is the reference without pseudo-prototypes.
#
#   KS="5 10 20 50 100" NEPOCHS=20 GPU=0 bash scripts/revision/e5_k_scaling.sh

SETTING=${SETTING:-cifar-20x5}
KS=${KS:-"5 10 20 50 100"}
NEPOCHS=${NEPOCHS:-20}
SEED=${SEED:-1}
DIR=$(dirname "$0")
PROFILE="--nepochs $NEPOCHS --no-diagnostics"

SETTING=$SETTING METHOD=adagauss SEEDS=$SEED TAG=-prof EXTRA="$PROFILE $EXTRA" bash $DIR/run.sh
for K in $KS
do
  SETTING=$SETTING METHOD=adagauss-plus SEEDS=$SEED TAG=-prof-k$K \
    EXTRA="$PROFILE --samples-per-class $K $EXTRA" bash $DIR/run.sh
done
