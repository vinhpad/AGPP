GPU=${GPU:-0}
SEEDS=${SEEDS:-1}
WANDB=${WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-adagauss-plus}
WANDB_GROUP=${WANDB_GROUP:-cifar-20x5}

for SEED in $SEEDS
do
  echo "=== AdaGauss+ CIFAR-100 20x5 (T=20, 5 cls/task): seed=$SEED ==="
  WB=""
#  [ "$WANDB" != "0" ] && WB="--use-wandb --wandb-project $WANDB_PROJECT --wandb-group $WANDB_GROUP --wandb-name cifar-20x5-s${SEED}"
  CUDA_VISIBLE_DEVICES=$GPU python src/main_incremental.py --approach ada_gauss \
    --seed $SEED --batch-size 256 --num-workers 4 --nepochs 200 \
    --datasets cifar100_icarl --num-tasks 20 --nc-first-task 5 \
    --lr 0.1 --weight-decay 5e-4 --adaptation-strategy full --S 64 --lamb 10 \
    --use-test-as-val --criterion ce --distillation projected \
    --rotation --normalize --multiplier 32 --distiller mlp --adapter attention \
    --gamma-supcon 1.0 --supcon-tau 0.07 --samples-per-class 10 \
    --gamma-sep 1 --sep-margin 10.0 \
    $WB \
    --exp-name 20x5/
done
