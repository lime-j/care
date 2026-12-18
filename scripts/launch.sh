#!/usr/bin/env bash
# Both backends use the same training code and configuration.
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
    echo "Usage: scripts/train_${model}_${size}_${epochs}ep.sh [--xla] DATA_ROOT [trainer options]" >&2
    exit 2
fi
data=$1
shift
devices=${NPROC_PER_NODE:-4}
output=${OUTPUT_DIR:-output}
cmd=("${PYTHON:-python}")
if [[ $backend == xla ]]; then
    cmd+=("$root/training/launch_xla.py" --single-host --num-devices "$devices")
elif [[ $devices != 1 ]]; then
    cmd+=(-m torch.distributed.run --standalone --nproc-per-node "$devices")
fi
cmd+=("$root/training/train.py" "$data" --output "$output" --experiment "$name")
if [[ -n ${CARE_ARGS:-} ]]; then
    # Preserve the recorded schedule and augmentation settings.
    cmd+=(--config "$CARE_ARGS" --resume "" --initial-checkpoint "")
else
    echo "Provisional recipe. See configs/imagenet.yaml for unverified settings." >&2
    cmd+=(--config "$root/configs/imagenet.yaml" --model "Efficientgvi_${model^^}"
          --img-size "$size" --epochs "$epochs")
    if [[ $backend == xla ]]; then
        cmd+=(--dataset tfds/imagenet2012:5.1.0)
    fi
fi
if [[ -n ${BATCH_SIZE:-} ]]; then
    cmd+=(--batch-size "$BATCH_SIZE")
fi
cmd+=("$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
export CARE_WORLD_SIZE="$devices"
exec "${cmd[@]}"
