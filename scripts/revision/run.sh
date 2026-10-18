#!/bin/bash
# Revision runner: one split x one method x several seeds. All revision experiments go through here so
# the shared AdaGauss configuration (inherited from the paper scripts) is written down once.
#
#   SETTING  cifar-10x10 | cifar-20x5 | tiny-10x20 | tiny-20x10 | imagenet-10x10 | imagenet-20x5
#   METHOD   adagauss-plus | adagauss | wo-sl
#   SEEDS    space-separated seeds (default "1 2 3 4 5"); use the same seeds for every method to pair runs
#   EXTRA    extra flags, appended last so they override the defaults (e.g. "--lamb 5")
#   TAG      suffix for --exp-name, so sweeps land in separate result folders
#
# Example: SETTING=cifar-10x10 METHOD=adagauss GPU=0 bash scripts/revision/run.sh

GPU=${GPU:-0}
SEEDS=${SEEDS:-"1 2 3 4 5"}
SETTING=${SETTING:-cifar-10x10}
METHOD=${METHOD:-adagauss-plus}
EXTRA=${EXTRA:-}
TAG=${TAG:-}

case $SETTING in
  cifar-10x10)    DATA="--datasets cifar100_icarl --num-tasks 10 --nc-first-task 10 --num-workers 4" ;;
  cifar-20x5)     DATA="--datasets cifar100_icarl --num-tasks 20 --nc-first-task 5 --num-workers 4" ;;
  tiny-10x20)     DATA="--datasets tiny --num-tasks 10 --nc-first-task 20 --num-workers 4" ;;
  tiny-20x10)     DATA="--datasets tiny --num-tasks 20 --nc-first-task 10 --num-workers 4" ;;
  imagenet-10x10) DATA="--datasets imagenet_subset_kaggle --num-tasks 10 --nc-first-task 10 --num-workers 8 --use-224" ;;
  imagenet-20x5)  DATA="--datasets imagenet_subset_kaggle --num-tasks 20 --nc-first-task 5 --num-workers 8 --use-224" ;;
  *) echo "Unknown SETTING: $SETTING"; exit 1 ;;
esac

# AdaGauss+ = AdaGauss + attention adapter + SupCon on pseudo-prototypes + separation loss
SUPCON="--gamma-supcon 1.0 --supcon-tau 0.07 --samples-per-class 10"
case $METHOD in
  adagauss-plus) METH="--adapter attention $SUPCON --gamma-sep 1.0 --sep-margin 10.0" ;;
  adagauss)      METH="--adapter mlp --gamma-supcon 0 --gamma-sep 0" ;;
  wo-sl)         METH="--adapter attention $SUPCON --gamma-sep 0 --sep-margin 10.0" ;;
  *) echo "Unknown METHOD: $METHOD"; exit 1 ;;
esac

for SEED in $SEEDS
do
  echo "=== $SETTING / $METHOD$TAG: seed=$SEED $EXTRA ==="
  CUDA_VISIBLE_DEVICES=$GPU python src/main_incremental.py --approach ada_gauss \
    --seed $SEED --batch-size 256 --nepochs 200 $DATA \
    --lr 0.1 --weight-decay 5e-4 --adaptation-strategy full --S 64 --lamb 10 \
    --use-test-as-val --criterion ce --distillation projected \
    --rotation --normalize --multiplier 32 --distiller mlp \
    $METH $EXTRA \
    --exp-name rev-$SETTING-$METHOD$TAG
done
