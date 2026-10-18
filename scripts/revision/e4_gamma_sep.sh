#!/bin/bash
# E4 (Reviewer #3, point 5, optional): sweep the separation weight gamma_sep at a fixed margin, to show
# that gamma_sep and m act differently (m sets which pairs are active, gamma_sep only scales them).
# gamma_sep=1 comes from E1; the active-pair fractions are logged as backbone/sep_active*.
#
#   GAMMAS="0.25 0.5 2 4" MARGIN=10.0 SEEDS="1 2 3" GPU=0 bash scripts/revision/e4_gamma_sep.sh

SETTING=${SETTING:-cifar-10x10}
GAMMAS=${GAMMAS:-"0.25 0.5 2 4"}
MARGIN=${MARGIN:-10.0}
SEEDS=${SEEDS:-"1 2 3"}
DIR=$(dirname "$0")

for GAMMA in $GAMMAS
do
  SETTING=$SETTING METHOD=adagauss-plus SEEDS="$SEEDS" TAG=-gsep$GAMMA-m$MARGIN \
    EXTRA="--gamma-sep $GAMMA --sep-margin $MARGIN $EXTRA" bash $DIR/run.sh
done
