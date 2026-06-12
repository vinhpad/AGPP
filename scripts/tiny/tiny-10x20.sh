#!/bin/bash
# AdaGauss+ — TinyImageNet, 10 tasks x 20 classes (T=10), trained from scratch.
# Full-method config from the paper (Sec. 4.1 "Hyperparameter Settings"):
#   lambda(PKD)=10, alpha(AC)=1.0, gamma_sep=0.5, gamma(supcon)=1.0,
#   sep-margin m=10.0, supcon-tau=0.07, samples-per-class k=10,
#   ResNet-18 backbone, S=64, SGD, batch size 256, 200 epochs.
# AdaGauss+ additions over the AdaGauss baseline: --adapter attention + the
# SupCon and separation-loss terms (the old baseline used --adapter mlp only).
# NOTE: --sep-margin defaults to 35.0 in code; the paper uses 10.0, set here.
#
# Override seeds / GPU from the env, e.g.:
#   SEEDS="1 2 3 4 5" GPU=0 bash scripts/tiny-10x10.sh
# Optional wandb logging: WANDB=1 (off by default).

GPU=${GPU:-0}
SEEDS=${SEEDS:-1}
WANDB=${WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-adagauss-plus}
WANDB_GROUP=${WANDB_GROUP:-tiny-10x10}

for SEED in $SEEDS
do
  echo "=== AdaGauss+ TinyImageNet T=10 (10 tasks x 20 cls/task): seed=$SEED ==="
  WB=""
  CUDA_VISIBLE_DEVICES=$GPU python src/main_incremental.py --approach ada_gauss \
    --seed $SEED --batch-size 256 --num-workers 4 --nepochs 200 \
    --datasets tiny --num-tasks 10 --nc-first-task 20 \
    --lr 0.1 --weight-decay 5e-4 --adaptation-strategy full --S 64 --lamb 10 \
    --use-test-as-val --criterion ce --distillation projected \
    --rotation --normalize --multiplier 32 --distiller mlp --adapter attention \
    --gamma-supcon 1.0 --supcon-tau 0.07 --samples-per-class 10 \
    --gamma-sep 1.0 --sep-margin 10.0 \
    $WB \
    --exp-name 10x10/
done
