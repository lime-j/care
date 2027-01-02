#!/usr/bin/env bash
# Common single-host launcher for the multi-GPU ImageNet releases.
set -euo pipefail
model=$1 size=$2 epochs=$3 gpus=$4 lr=$5
shift 5
: "${DATA:?Set DATA to the prepared ImageNet directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to the directory for this run}"
root=$(cd "$(dirname "$0")/.." && pwd)
local_batch=$((2048 / gpus))
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DALI_HHT=250000

for f in train.bin train_offsets.npy train_labels.npy "val_${size}.raw" val_labels.npy; do
    test -s "$DATA/$f" || { echo "Missing $DATA/$f" >&2; exit 2; }
done
args=()
if [[ $# -eq 1 && $1 = --resume ]]; then
    checkpoint="$OUTPUT_DIR/last.pth.tar"
    test -s "$checkpoint" || { echo "Missing $checkpoint" >&2; exit 2; }
    args+=(--resume "$checkpoint")
elif [[ $# -eq 0 ]]; then
    mkdir -p "$(dirname "$OUTPUT_DIR")"
    mkdir "$OUTPUT_DIR"
else
    echo "Only --resume is supported" >&2
    exit 2
fi

exec "${PYTHON:-python3}" -u -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
    "$root/scripts/train_care_fast.py" --model "carenet_$model" --img-size "$size" \
    --data-dir "$DATA" --data-mode dali_gpu_pil --output-dir "$OUTPUT_DIR" \
    --batch-size 2048 --bn-group-size "$local_batch" --mixup-group-size "$local_batch" \
    --grad-accum 1 --precision bf16 --tf32 --seed 42 --steps-per-epoch 632 \
    --epochs "$epochs" --warmup-epochs 20 --cooldown-epochs 10 --max-epochs "$((epochs + 10))" \
    --lr "$lr" --warmup-lr 2e-6 --min-lr 2e-5 --weight-decay 0.05 --clip-grad 0.02 \
    --ema-decay 0.9995 --mesa-start-epoch "$((epochs / 4))" --mesa-scale 1 --ra-mstd 0.5 \
    --workers 8 --decode-threads 8 --val-batch-size 256 --dali-prefetch 2 \
    --dali-hot-bytes 160000000000 --val-base-interval 5 --log-interval 50 --save-interval 50 \
    "${args[@]}"
