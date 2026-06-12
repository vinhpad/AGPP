#!/bin/bash
# AdaGauss+ — ImageNet-Subset (100 classes), T=20 tasks x 5 classes/task, from
# scratch. ImageNet-Subset splits evenly into 20 x 5 = 100 classes
# (--num-tasks 20 --nc-first-task 5).
#
# Full-method config from the paper (Sec. 4.1 "Hyperparameter Settings"):
#   lambda(PKD)=10, alpha(AC)=1.0, gamma_sep=0.5, gamma(supcon)=1.0,
#   sep-margin m=10.0, supcon-tau=0.07, samples-per-class k=10,
#   ResNet-18 backbone, S=64, SGD, batch size 256, 200 epochs.
# Shares the imagenet-10x10.sh backbone settings; only the task split changes.
# AdaGauss+ additions over the AdaGauss baseline: --adapter attention + the
# SupCon and separation-loss terms (the old baseline used --adapter mlp only).
# ImageNet-specific: --use-224 (224x224 ResNet-18 stem), more workers, --dump.
# NOTE: --sep-margin defaults to 35.0 in code; the paper uses 10.0, set here.
#
# Override seeds / GPU from the env, e.g.:
#   SEEDS="0 1 2" GPU=0 bash scripts/imagenet-20x5.sh
# Optional wandb logging: WANDB=1 (off by default).

GPU=${GPU:-0}
SEEDS=${SEEDS:-0}
WANDB=${WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-adagauss-plus}
WANDB_GROUP=${WANDB_GROUP:-imagenet-20x5}

for SEED in $SEEDS
do
  echo "=== AdaGauss+ ImageNet-Subset 20x5 (T=20, 5 cls/task): seed=$SEED ==="
  WB=""
  CUDA_VISIBLE_DEVICES=$GPU python src/main_incremental.py --approach ada_gauss \
    --seed $SEED --batch-size 256 --num-workers 8 --nepochs 200 --use-224 \
    --datasets imagenet_subset_kaggle --num-tasks 20 --nc-first-task 5 \
    --lr 0.1 --weight-decay 5e-4 --adaptation-strategy full --S 64 --lamb 10 \
    --use-test-as-val --criterion ce --distillation projected \
    --rotation --normalize --multiplier 32 --distiller mlp --adapter attention \
    --gamma-supcon 1.0 --supcon-tau 0.07 --samples-per-class 10 \
    --gamma-sep 1 --sep-margin 10.0 \
    $WB \
    --dump --exp-name 20x5/
done
