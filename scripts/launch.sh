#!/usr/bin/env bash
# Shared implementation for the six CaReNet ImageNet entry points.
set -euo pipefail
model=$1 size=$2 epochs=$3
shift 3
name="carenet_${model}_${size}_${epochs}ep"
root=$(cd "$(dirname "$0")/.." && pwd)
backend=torch
if [[ ${1:-} == --xla ]]; then
    backend=xla
    shift
fi
if [[ $# -eq 0 || $1 == -* ]]; then
    echo "Usage: scripts/train_${model}_${size}_${epochs}ep.sh [--xla] DATA_DIR [trainer options]" >&2
    exit 2
fi
data=$1
shift
devices=${NPROC_PER_NODE:-4}
batch=${BATCH_SIZE:-512}
output=${OUTPUT_DIR:-output}
python=${PYTHON:-python}
common=(--batch-size "$batch" --lr 0.0025 --min-lr 0.00002 --weight-decay 0.05)
if [[ $backend == xla ]]; then
    repo=${TIMM_PJRT_DIR:?Set TIMM_PJRT_DIR to the timm-pjrt checkout}
    # The fork adds cooldown after the scheduled epochs.
    cmd=("$python" "$repo/launch_xla.py" --single-host --num-devices "$devices"
         "$repo/train.py" "$data" --dataset tfds/imagenet2012:5.1.0
         --model "Efficientgvi_${model^^}" --img-size "$size"
         --epochs "$((epochs - 10))" --warmup-epochs 20 --cooldown-epochs 10
         --opt adamw --opt-eps 1e-8 --opt-betas 0.9 0.999 --sched cosine
         --warmup-lr 2e-6 --clip-grad 0.02 --model-ema --model-ema-decay 0.9995
         --mixup 0.8 --cutmix 1.0 --mixup-switch-prob 0.5 --smoothing 0.1
         --aa rand-m9-mstd0.5-inc1 --reprob 0.25 --workers 8 --pin-mem
         --output "$output" --experiment "$name")
else
    cmd=("$python")
    if [[ $devices != 1 ]]; then
        cmd+=(-m torch.distributed.run --standalone --nproc-per-node "$devices")
    fi
    cmd+=("$root/train.py" "$data" --model "$model" --size "$size"
          --epochs "$epochs" --warmup 20 --cooldown 10 --output "$output/$name.pt")
fi
cmd+=("${common[@]}" "$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
exec "${cmd[@]}"
