# CaRe · Critical Parameter Rectification for Efficient Visual Modeling

**Mingjia Li, Hongkun Xiong, Yuheng Shi, Hengxing Liu, Xiaojie Guo**


During training, CaRe learns which entries of a convolution kernel to adjust.
A gate controls the correction for each weight.

$$
W = W_{\mathrm{base}} + W_{\mathrm{aux}} \odot \mathrm{Softplus}(W_{\mathrm{gate}})
$$

The gate depends only on the learned parameters. At deployment, `merge()`
folds the correction into a standard convolution, eliminating the gate and
auxiliary weights from the inference graph.

[CaRe layers](care/layers.py) · [CaReNet](care/model.py) · [Pretrained M1](#pretrained-m1) · [Reproduce on GPU](#reproduce-on-gpu) · [Reproduce on TPU](#reproduce-on-tpu) · [Evaluation](#evaluate-and-export)

## ImageNet-1K results

### GPU reproduction

| Model | Input | Epochs | EMA top-1 | Merged top-1 | Merged top-5 | Training script |
|---|---:|---:|---:|---:|---:|---|
| [CaReNet-M1](https://huggingface.co/lime-j/carenet) | 224 | 300 | 73.680% | **73.674%** | **91.372%** | [1 GPU](scripts/train_m1_224_300ep_fast.sh) |
| [CaReNet-M2](https://huggingface.co/lime-j/carenet/tree/main/carenet-m2) | 224 | 300 | 75.936% (BF16) | **75.918%** (BF16) | **92.692%** (BF16) | [4 GPUs](scripts/train_care_fast.py) |
| [CaReNet-M3](https://huggingface.co/lime-j/carenet/tree/main/carenet-m3) | 224 | 300 | 78.314% (BF16) | **78.318%** (BF16) | **94.100%** (BF16) | [4 GPUs](scripts/train_care_fast.py) |
| [CaReNet-M4](https://huggingface.co/lime-j/carenet/tree/main/carenet-m4) | 224 | 300 | 79.720% (BF16) | **79.710%** (BF16) | **94.650%** (BF16) | [8 GPUs](scripts/train_care_fast.py) |
| [CaReNet-M4](https://huggingface.co/lime-j/carenet/tree/main/carenet-m4-256-300ep) | 256 | 300 | 80.488% (BF16) | **80.476%** (BF16) | **95.016%** (BF16) | [8 GPUs](scripts/train_care_fast.py) |
| [CaReNet-M4](https://huggingface.co/lime-j/carenet/tree/main/carenet-m4-256-450ep) | 256 | 450 | 80.634% (BF16) | **80.624%** (BF16) | **95.046%** (BF16) | [8 GPUs](scripts/train_care_fast.py) |

The merged scores measure the downloadable weights on all 50,000 ImageNet-1K validation images.

### Original TPU results

Each row links to the training script for that model, resolution and schedule.
See [Reproduce on TPU](#reproduce-on-tpu) for setup and usage.

| Model | Input | Epochs | Top-1 (%) | Params (M) | Training script |
|---|---:|---:|---:|---:|---|
| CaReNet-M1 | 224 | 300 | 73.6 | 6.7 | [train_m1_224_300ep.sh](scripts/train_m1_224_300ep.sh) |
| CaReNet-M2 | 224 | 300 | 76.0 | 13.9 | [train_m2_224_300ep.sh](scripts/train_m2_224_300ep.sh) |
| CaReNet-M3 | 224 | 300 | 78.3 | 16.9 | [train_m3_224_300ep.sh](scripts/train_m3_224_300ep.sh) |
| CaReNet-M4 | 224 | 300 | 79.8 | 19.6 | [train_m4_224_300ep.sh](scripts/train_m4_224_300ep.sh) |
| CaReNet-M4 | 256 | 300 | 80.4 | 19.6 | [train_m4_256_300ep.sh](scripts/train_m4_256_300ep.sh) |
| CaReNet-M4 | 256 | 450 | 80.6 | 19.6 | [train_m4_256_450ep.sh](scripts/train_m4_256_450ep.sh) |

## Pretrained M1

From the repository root, run `python -m pip install -e '.[hub]' torchvision`.
The first call downloads [M1](https://huggingface.co/lime-j/carenet/tree/main/carenet-m1)
into the Hugging Face cache. Inference uses standard PyTorch operations.

```python
import torch
from PIL import Image
from torchvision import transforms as T
from care import load_pretrained

model = load_pretrained("m1")
preprocess = T.Compose([
    T.Resize(248, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])
image = Image.open("image.jpg").convert("RGB")
with torch.inference_mode():
    logits = model(preprocess(image).unsqueeze(0))
    print(logits.argmax(dim=1).item())  # ImageNet-1K class index
```

For offline inference, download
[`model.safetensors`](https://huggingface.co/lime-j/carenet/resolve/main/carenet-m1/model.safetensors)
and call `care.checkpoint.load_model("model.safetensors", "m1")`.

## Merge a model

Install the model package from the repository root with
`python -m pip install -e .`. This example verifies that merging preserves
the logits of a randomly initialized CaReNet-M1.

```python
import torch
from care import CaReNet, merge

model = CaReNet("carenet_m1").eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    deployed = merge(model)
    torch.testing.assert_close(model(x), deployed(x))
    print(deployed(x).shape)  # [1, 1000]
```

## Training

### Reproduce on GPU

All runs use a global batch of 2,048 images, 632 updates per epoch and
20 warmup epochs within the cosine schedule. The 224 × 224 runs use a
configured learning rate of 0.00275. Both 256 × 256 M4 runs use 0.0025.

| Model | GPUs | Images per GPU | BN and Mixup group size | Precision |
|---|---:|---:|---:|---|
| M1 | 1 | 2,048 | 512 | FP32 with TF32 |
| M2, M3 | 4 | 512 | 512 | BF16 |
| M4 | 8 | 256 | 256 | BF16 |

#### Prepare ImageNet-1K

The [GPU trainer](scripts/train_care_fast.py) uses CUDA Graphs, NVIDIA DALI
and [Triton kernels](care/ops) for CaRe layers and RandAugment.
The M1 run used Python 3.12, PyTorch 2.12.0 and torchvision 0.27.0
for CUDA 13.0, Triton 3.7.0, DALI 2.5.0 and nvImageCodec 0.10.1.12.
Use a CUDA environment with these components and install the data dependencies
with `python -m pip install -e . numpy pillow pyyaml pyarrow`.

With access to ImageNet-1K, prepare the full-resolution training JPEGs and
the validation crops in a fresh directory. The preparation script downloads
both splits. Skip it if the indexed data and validation cache already exist.

```bash
export DATA=/data/imagenet-indexed
python scripts/prepare_imagenet_bin.py --train-repo benjamin-paine/imagenet-1k \
  --out-dir "$DATA" --val-raw-path "$DATA/val_224.raw"
```

For M4 at 256 × 256, reuse the training JPEGs and build a separate validation
cache from the original images. Run this from the repository root. The loader
resizes the shorter side to 284 pixels and takes a 256 × 256 center crop.

```bash
python - <<'CACHE'
import os
from pathlib import Path
from scripts.prepare_imagenet_bin import pack_val_raw

root = Path(os.environ["DATA"])
pack_val_raw("benjamin-paine/imagenet-1k", "validation", root,
             root / "val_256.raw", img_size=256, crop_pct=0.9, workers=8)
CACHE
```

#### M1 on one GPU

Run the [M1 script](scripts/train_m1_224_300ep_fast.sh) with a fresh output directory.

```bash
OUTPUT_DIR=output/m1-gpu bash scripts/train_m1_224_300ep_fast.sh
```

The script resumes from `last.pth.tar` after epochs 2 and 4 to match the
decoder settings and augmentation restarts of the release run. It stops
after 300 epochs (189,600 updates), before cooldown. The best EMA checkpoint
is saved to `output/m1-gpu/best.pth.tar`.

#### M2, M3 and M4 on multiple GPUs

Set `model` to `m2`, `m3` or `m4` and use a fresh output directory for each
run. The command launches one process per GPU on a single host. Each process
uses its local batch for batch normalization and Mixup/CutMix.

```bash
model=m4
size=224
epochs=300
# For M4 at 256, set size=256 and choose epochs=300 or epochs=450.
lr=0.00275
if [ "$size" = 256 ]; then lr=0.0025; fi
mesa_start=$((epochs / 4))
out="output/$model-$size-${epochs}ep"
gpus=4
if [ "$model" = m4 ]; then gpus=8; fi
local_batch=$((2048 / gpus))
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
torchrun --standalone --nproc-per-node="$gpus" scripts/train_care_fast.py \
  --model "carenet_$model" --img-size "$size" --data-dir "$DATA" --data-mode dali_gpu_pil \
  --output-dir "$out" --precision bf16 --tf32 --seed 42 \
  --batch-size 2048 --bn-group-size "$local_batch" --mixup-group-size "$local_batch" \
  --steps-per-epoch 632 --epochs "$epochs" --warmup-epochs 20 --cooldown-epochs 10 \
  --lr "$lr" --warmup-lr 2e-6 --min-lr 2e-5 --weight-decay 0.05 --clip-grad 0.02 \
  --ema-decay 0.9995 --mesa-start-epoch "$mesa_start" --mesa-scale 1 --ra-mstd 0.5 \
  --workers 8 --decode-threads 8 --val-batch-size 256 --dali-prefetch 2 \
  --dali-hot-bytes 160000000000 --val-base-interval 5 --save-interval 50
```

The multi-GPU runs include 10 cooldown epochs after the scheduled epochs.
The 450-epoch M4 run starts from scratch. MESA starts at zero-based epoch
112 for 450 epochs and 75 for 300 epochs.
The trainer selects `best.pth.tar` by EMA top-1 across the entire run.
To continue an interrupted run, append `--resume "$out/last.pth.tar"`
to the same command.

### Reproduce on TPU

On a TPU v4-8 host with Python 3.11, run `python -m pip install -e ".[train]"`
to install PyTorch 2.6.0 and torchvision 0.21.0. Install a matching version
of PyTorch/XLA, TensorFlow CPU and TensorFlow Datasets. Prepare the train
and validation splits of `imagenet2012:5.1.0` under your TFDS root.

Choose a script from the [TPU results table](#original-tpu-results) and pass
`--xla` before the TFDS root. For example, to train M4 at 256 × 256 for
450 epochs, run

```bash
bash scripts/train_m4_256_450ep.sh --xla /data/tfds
```

Set `DRY_RUN=1` to preview the launch command.

#### Training recipe

All six scripts use the same [trainer](training/train.py) and
[ImageNet configuration](configs/imagenet.yaml). If you change the batch
size, use `--lr` to adjust the learning rate. Please note that previous methods, say, EfficientViM and SHViT use MESA. To make a fair comparison, we keep MESA settings aligned with previous methods.

| Setting | Value |
|---|---|
| Global batch | 2,048 (4 × 512) |
| AdamW | β₁ = 0.9, β₂ = 0.999, ε = 1e-8, weight decay 0.05 |
| Learning rate | 20-epoch warmup from 2e-6, configured LR 0.00275 for M1 and 0.0025 for M2–M4, cosine decay to 2e-5 |
| Gradient clipping | Global norm 0.02 |
| EMA | Decay 0.9995, EMA validation for checkpoint selection |
| MESA | Enabled from zero-based epoch 75 (300) or 112 (450) |
| Mixup / CutMix | Batch mode, α = 0.8 / 1.0, switch probability 0.5 |
| Augmentation | `rand-m9-mstd0.5-inc1`, horizontal flip 0.5, pixel erasing 0.25 |
| Label smoothing | 0.1 |
| Seed | 42 |

The [scheduler](training/timm/scheduler/scheduler_factory.py) includes warmup
in the 300- or 450-epoch schedule and adds 10 cooldown epochs.
Use `--lr 0.0025` for the previous M1 default. `CARE_ARGS` preserves the
learning rate stored in the supplied configuration.

#### Checkpoints and repeat runs

The trainer selects `best.pth.tar` by EMA validation accuracy. Each run also
saves `last.pth.tar`, `summary.csv` and `args.yaml` in
`output/carenet_<model>_<size>_<epochs>ep/`.

To start a fresh run with saved settings, pass `args.yaml` through `CARE_ARGS`
and choose a new output directory. Use the same backend and device count.
Command-line options override the saved settings.

```bash
CARE_ARGS=/runs/m1/args.yaml OUTPUT_DIR=output/replay \
  bash scripts/train_m1_224_300ep.sh --xla /data/tfds
```

### CPU smoke test

Install the training dependencies with `python -m pip install -e ".[train]"`.
Use a small ImageFolder dataset with `train/<class>/` and `val/<class>/`
directories to check the training loop for one epoch.

```bash
NPROC_PER_NODE=1 BATCH_SIZE=2 OUTPUT_DIR=output/smoke \
  bash scripts/train_m1_224_300ep.sh /data/imagenet --force-cpu --workers 0 \
  --epochs 1 --warmup-epochs 0 --cooldown-epochs 0
```

## Evaluate and export

To evaluate the released weights, pass an ImageFolder validation split with
the 1,000 ImageNet class directories in class-index order.

```bash
python evaluate.py model.safetensors --model m1 --val /data/imagenet/val \
  --no-tf32 --batch-size 256
```

To export the cached EMA kernels from the GPU trainer, install the `hub`
extra and run the following commands. Use a fresh export path. A `.pt`
extension selects the PyTorch state dict format.

```bash
python evaluate.py output/m1-gpu/best.pth.tar --model m1 --export m1-merged.safetensors
python evaluate.py m1-merged.safetensors --model m1 --val /data/imagenet/val --no-tf32 --batch-size 256
```

Use `--size 256` for 256-pixel models. Validation uses bicubic resizing and
a center crop with a default crop ratio of 0.9.

<details>
<summary>Checkpoint loading options</summary>

For native training checkpoints, the [loader](care/checkpoint.py) uses EMA
weights and the stored convolution kernels. Use `--no-ema` for the base model
or `--no-cached` to recompute kernels from the learned parameters.
Recomputing kernels after EMA can change the logits.

For raw weights and older `state_dict` or `state_dict_ema` checkpoints,
the loader recomputes kernels by default. Use `--cached` to select stored
kernels when available.

</details>

## Acknowledgments

We thank the Google TPU Research Cloud (TRC) program for providing the TPU
resources used in this research.

CaReNet builds on EfficientViM and the PyTorch Image Models (timm) training
code.

## License

[Apache 2.0](LICENSE) · [Implementation credits](NOTICE)
