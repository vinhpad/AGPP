GPU=${GPU:-0}
SEEDS=${SEEDS:-0}
WANDB=${WANDB:-0}
WANDB_PROJECT=${WANDB_PROJECT:-adagauss-plus}
WANDB_GROUP=${WANDB_GROUP:-aircraft-10x10}

for SEED in $SEEDS
do
  echo "=== AdaGauss+ FGVC-Aircraft 10x10 (T=10, 10 cls/task): seed=$SEED ==="
  WB=""
  CUDA_VISIBLE_DEVICES=$GPU python src/main_incremental.py --approach ada_gauss \
    --seed $SEED --batch-size 256 --num-workers 8 --nepochs 200 \
    --datasets aircraft --num-tasks 10 --nc-first-task 10 --pretrained-net --use-224 \
    --lr 0.1 --weight-decay 5e-4 --adaptation-strategy full --S 64 --lamb 10 \
    --use-test-as-val --criterion ce --distillation projected \
    --normalize --multiplier 32 --distiller mlp --adapter attention \
    --gamma-supcon 1.0 --supcon-tau 0.07 --samples-per-class 10 \
    --gamma-sep 1.0 --sep-margin 10.0 \
    $WB \
    --exp-name 10x10/
done
