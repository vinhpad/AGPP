#!/bin/bash
# Leave-one-out ("w/o") ablation of the three AdaGauss+ contributions, on top of the
# full method (cf. paper Table 4 / Sec. 3.2-3.4; CIFAR-100, T=10, training from scratch).
#
# Components toggled (everything else mirrors scripts/cifar-10x10.sh = the full method):
#   SL = Inter-Class Separation loss   -> --gamma-sep    (0.5 on / 0 off)
#   CL = SupCon pseudo-prototype loss  -> --gamma-supcon (1.0 on / 0 off)
#   AA = Attention-Based Adapter       -> --adapter      (attention on / mlp off)
# CA (Covariance Adaptation, --adaptation-strategy full) belongs to the AdaGauss
# baseline and stays ON in every run, so it is not ablated here.
#
# 4 configs x 5 seeds = 20 runs. Each config writes to its own results folder:
#   ../results/cifar100_icarl_ada_gauss_10x10-abl-<config>/
# (Note: training writes to ../results by default; the scripts/analyze_*.py tools read
#  from <repo>/results, so move/symlink the run folders there before analyzing.)
#
# Run from the repo root. Override seeds / GPU from the env, e.g.:
#   SEEDS="1 2 3" GPU=0 bash scripts/cifar-10x10-ablation.sh

GPU=${GPU:-0}
SEEDS=${SEEDS:-"1 2 3 4 5"}

# run_cfg <name> <adapter> <gamma_supcon> <gamma_sep>
run_cfg () {
  local NAME=$1 ADAPTER=$2 GSUPCON=$3 GSEP=$4
  echo "=== ablation [$NAME]  seed=$SEED  adapter=$ADAPTER  gamma_supcon=$GSUPCON  gamma_sep=$GSEP ==="
  CUDA_VISIBLE_DEVICES=$GPU python src/main_incremental.py --approach ada_gauss \
    --seed $SEED --batch-size 256 --num-workers 4 --nepochs 200 \
    --datasets cifar100_icarl --num-tasks 10 --nc-first-task 10 \
    --lr 0.1 --weight-decay 5e-4 --adaptation-strategy full --S 64 --lamb 10 \
    --use-test-as-val --criterion ce --distillation projected \
    --rotation --normalize --multiplier 32 --distiller mlp \
    --adapter $ADAPTER \
    --gamma-supcon $GSUPCON --supcon-tau 0.07 --samples-per-class 10 \
    --gamma-sep $GSEP --sep-margin 10 \
    --exp-name 10x10-abl-${NAME}/
}

for SEED in $SEEDS
do
  #        name    adapter     g_supcon  g_sep    # description
  run_cfg  full    attention   1.0       0.5      # all three contributions ON
  run_cfg  wo-sl   attention   1.0       0.0      # w/o Inter-Class Separation (SL)
  run_cfg  wo-cl   attention   0.0       0.5      # w/o SupCon pseudo-prototypes (CL)
  run_cfg  wo-aa   mlp         1.0       0.5      # w/o Attention adapter (AA -> MLP)
done
