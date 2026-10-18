#!/bin/bash
# E3 (Reviewer #3, point 5): sensitivity to the distillation weight lambda, for both methods.
# lambda=10 is the default and comes from E1, so it is not repeated here (use the same SEEDS as E1).
#
#   LAMBDAS="1 5 20 50" SEEDS="1 2 3" GPU=0 bash scripts/revision/e3_lambda.sh

SETTING=${SETTING:-cifar-10x10}
LAMBDAS=${LAMBDAS:-"1 5 20 50"}
SEEDS=${SEEDS:-"1 2 3"}
DIR=$(dirname "$0")

for LAMB in $LAMBDAS
do
  for METHOD in adagauss-plus adagauss
  do
    SETTING=$SETTING METHOD=$METHOD SEEDS="$SEEDS" TAG=-lamb$LAMB EXTRA="--lamb $LAMB $EXTRA" bash $DIR/run.sh
  done
done
