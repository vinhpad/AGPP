GPU=${GPU:-0}
SEEDS=${SEEDS:-0}
WANDB=${WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-adagauss-plus}
WANDB_GROUP=${WANDB_GROUP:-cub-20x10}

for SEED in $SEEDS
do
  echo "=== AdaGauss+ CUB-200 20x10 (T=20, 10 cls/task): seed=$SEED ==="
  WB=""
  CUDA_VISIBLE_DEVICES=$GPU python src/main_incremental.py --approach ada_gauss \
    --seed $SEED --batch-size 128 --num-workers 8 --nepochs 200 \
    --datasets cub200 --num-tasks 20 --nc-first-task 10 --pretrained-net --use-224 \
    --lr 0.1 --lr-adapter 0.1 \
    --weight-decay 5e-4 --adaptation-strategy full --S 32 --lamb 1.0 \
    --use-test-as-val --criterion ce --distillation mlp \
    --normalize --multiplier 32 --distiller mlp --adapter attention \
    --gamma-supcon 1.0 --supcon-tau 0.07 --samples-per-class 10 \
    --gamma-sep 1.0 --sep-margin 10.0 \
    $WB \
    --exp-name 20x10/
done
