#!/usr/bin/env bash
# Reproduce the single-GPU ImageNet-1K run used for the M1 release.
set -euo pipefail
: "${DATA:?Set DATA to the prepared ImageNet directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new directory for this run}"
root=$(cd "$(dirname "$0")/.." && pwd)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for f in train.bin train_offsets.npy train_labels.npy val_224.raw val_labels.npy; do
    test -s "$DATA/$f" || { echo "Missing $DATA/$f" >&2; exit 2; }
done
mkdir -p "$(dirname "$OUTPUT_DIR")"
mkdir "$OUTPUT_DIR"
out=$(realpath "$OUTPUT_DIR")
common=(
    --data-dir "$DATA" --output-dir "$out" --model carenet_m1 --data-mode dali_gpu_pil
    --batch-size 2048 --bn-group-size 512 --mixup-group-size 512 --grad-accum 1
    --precision fp32 --tf32 --seed 42 --steps-per-epoch 632
    --epochs 300 --cooldown-epochs 10 --warmup-epochs 20
    --lr 0.00275 --min-lr 2e-5 --warmup-lr 2e-6 --weight-decay 0.05 --clip-grad 0.02
    --ema-decay 0.9995 --mesa-start-epoch 75 --mesa-scale 1 --ra-mstd 0.5
    --val-batch-size 256 --decode-threads 8 --dali-prefetch 2 --dali-hot-bytes 84000000000
    --val-base-interval 5 --log-interval 50 --save-interval 50
)

# Keep the two original decoder restarts, which also reset augmentation RNGs.
# --max-epochs caps the loop without changing the 300-epoch cosine schedule.
train_segment() {
    local end=$1 workers=$2 threshold=$3
    local options=(--max-epochs "$((end + 1))")
    if (( end > 2 )); then
        options+=(--resume "$out/last.pth.tar")
    fi
    DALI_HHT="$threshold" "${PYTHON:-python3}" -u "$root/scripts/train_care_fast.py" \
        "${common[@]}" --workers "$workers" "${options[@]}" 2>&1 | tee -a "$out/train.log"
    test -s "$out/last.pth.tar"
    test "$(tail -1 "$out/summary.csv" | cut -d, -f1)" = "$end"
    cp "$out/args.yaml" "$out/args_ep$end.yaml"
}
train_segment 2 10 250000
train_segment 4 14 0
train_segment 299 16 250000
