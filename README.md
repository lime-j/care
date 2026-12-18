# CaRe · Critical Parameter Rectification for Efficient Visual Modeling

**Mingjia Li, Hongkun Xiong, Yuheng Shi, Hengxing Liu, Xiaojie Guo**

CaRe trains a correction for each convolution kernel. The gate depends only on
the parameters, so deployment needs one ordinary convolution per CaRe layer.

```text
W = W_base + W_aux * softplus(W_gate)
```

[CaReConv2d and merge](care/layers.py) · [CaReNet and Simple Attention](care/model.py) · [Checkpoint loading](care/checkpoint.py)

## Try it

Use Python 3.11 for training. The tested CPU stack uses PyTorch 2.6.0 and torchvision 0.21.0. From the repository root,
install with `python -m pip install -e ".[train]"`. For model use alone,
`python -m pip install -e .` requires only PyTorch at runtime.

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

The example uses random weights. Run `python -m unittest discover -s tests -v`
to check gradients, conversion, legacy checkpoint loading and all four variants.

## ImageNet-1K

All six launchers use the [shared ImageNet recipe](configs/imagenet.yaml)
and [development trainer](training/train.py). The recipe comes from the
recorded EfficientViM-M1 run of November 25, 2025. It uses the CaRe paper's
peak LR of **0.0025** in place of the recorded 0.002. Each launcher selects
the CaReNet variant, input resolution, schedule length and output directory.
The reported top-1 scores have not been independently reproduced here.

Top-1 accuracy and parameter counts are from the paper.

| Model | Input | Epochs | Top-1 (%) | Params (M) | Training script |
|---|---:|---:|---:|---:|---|
| M1 | 224 | 300 | 73.6 | 6.7 | [train_m1_224_300ep.sh](scripts/train_m1_224_300ep.sh) |
| M2 | 224 | 300 | 76.0 | 13.9 | [train_m2_224_300ep.sh](scripts/train_m2_224_300ep.sh) |
| M3 | 224 | 300 | 78.3 | 16.9 | [train_m3_224_300ep.sh](scripts/train_m3_224_300ep.sh) |
| M4 | 224 | 300 | 79.8 | 19.6 | [train_m4_224_300ep.sh](scripts/train_m4_224_300ep.sh) |
| M4 | 256 | 300 | 80.4 | 19.6 | [train_m4_256_300ep.sh](scripts/train_m4_256_300ep.sh) |
| M4 | 256 | 450 | 80.6 | 19.6 | [train_m4_256_450ep.sh](scripts/train_m4_256_450ep.sh) |

All variants use state sizes
64, 32 and 16. Progressive Stage Fusion weights the three context heads and
the final spatial head by 0.2, 0.4, 0.6 and 0.8 respectively.

## Training

Run from a clone with the training dependencies installed. Both backends
use [the same trainer](training/train.py) and the original
[CaReNet models](training/timm/models/carenet.py). The compact
`care` package is for integration and deployment. The previous simplified
training loop has been removed.

The registered model names are `carenet_m1`, `carenet_m2`, `carenet_m3` and
`carenet_m4`. The Python inference API and evaluation script also accept
`m1` through `m4` as shorthand.

### TPU v4-8

Use a TPU environment with compatible PyTorch/XLA, TensorFlow CPU and
TensorFlow Datasets packages. Prepare the train and validation splits of
`imagenet2012:5.1.0` under the TFDS root. Choose one experiment below.

```bash
bash scripts/train_m1_224_300ep.sh --xla /data/tfds
bash scripts/train_m2_224_300ep.sh --xla /data/tfds
bash scripts/train_m3_224_300ep.sh --xla /data/tfds
bash scripts/train_m4_224_300ep.sh --xla /data/tfds
bash scripts/train_m4_256_300ep.sh --xla /data/tfds
bash scripts/train_m4_256_450ep.sh --xla /data/tfds
```

### Shared recipe

| Setting | Value |
|---|---|
| Global batch | 2,048 (4 × 512) |
| AdamW | β₁ = 0.9, β₂ = 0.999, ε = 1e-8, weight decay 0.05 |
| Learning rate | 20-epoch warmup from 2e-6, configured peak 0.0025, cosine decay to 2e-5 |
| Gradient clipping | Global norm 0.02 |
| EMA | Decay 0.9995, EMA validation for checkpoint selection |
| MESA | Enabled from zero-based epoch 75 (300) or 112 (450) |
| Mixup / CutMix | Batch mode, α = 0.8 / 1.0, switch probability 0.5 |
| Augmentation | `rand-m9-mstd0.5-inc1`, horizontal flip 0.5, pixel erasing 0.25 |
| Label smoothing | 0.1 |
| Seed | 42 |

The recorded run sets `epochs: 300` and `cooldown_epochs: 10`. The
[development scheduler](training/timm/scheduler/scheduler_factory.py) counts
warmup within the cosine schedule and adds cooldown afterward. The 300 and
450 labels therefore correspond to **310 and 460 total epochs** respectively.
The trainer starts MESA at `int(0.25 * epochs)` before adding cooldown.

### Local ImageFolder or CUDA

Pass the **dataset root** containing both `train/<class>/` and `val/<class>/`.
Omit `--xla` to use ImageFolder. The default launcher uses four CUDA processes.
For a CPU smoke test, use one process and a small batch.

```bash
bash scripts/train_m1_224_300ep.sh /data/imagenet
NPROC_PER_NODE=1 BATCH_SIZE=2 OUTPUT_DIR=output/smoke \
  bash scripts/train_m1_224_300ep.sh /data/imagenet --force-cpu --workers 0 \
  --epochs 1 --warmup-epochs 0 --cooldown-epochs 0
```

Use the smoke command with a tiny dataset. Changing the batch size leaves
the explicit LR unchanged. Set `DRY_RUN=1` to print the launch command.
ImageFolder and TFDS differ in decoding and sampling.

### Record and replay

Each experiment writes `args.yaml`, `summary.csv`, `best.pth.tar` and
`last.pth.tar` under `$OUTPUT_DIR/carenet_<model>_<size>_<epochs>ep/`
(default root `output`). Use a new output directory per run.

To replay a matching run from scratch, point `CARE_ARGS` at its saved
`args.yaml`. This replaces the shared configuration, including the
model, dataset type, size and epoch count. The launcher sets the data and
output paths and clears the resume and initial checkpoint paths. Use the
same backend and device count as the recorded run. Extra command-line
options override the file.

```bash
CARE_ARGS=/runs/m1/args.yaml OUTPUT_DIR=output/replay \
  bash scripts/train_m1_224_300ep.sh --xla /data/tfds
```

## Evaluate and export

The trainer evaluates the EMA model when enabled and uses its validation
metric for checkpoint selection. For ImageFolder validation and export, run

```bash
python evaluate.py output/carenet_m1_224_300ep/best.pth.tar --model carenet_m1 \
  --val /data/imagenet/val --export m1-merged.pt
python evaluate.py m1-merged.pt --model carenet_m1 --val /data/imagenet/val
```

Choose a fresh export path. Use `--size 256` for 256-pixel runs. The default
validation crop ratio is 0.9 with bicubic resizing. Match any recorded override
using `--crop-pct`. No pretrained weights are bundled.

For native training checkpoints the loader selects `model_ema` when present
and reads the stored convolution buffers, matching the development evaluation
path. Use `--no-ema` for the base model and `--no-cached` to recompute weights
from the auxiliary, gate and base tensors. Recomputing can change EMA logits.
Raw tensors and older `state_dict` / `state_dict_ema` checkpoints default to
recomputation. Use `--cached` for those with stored kernels. The loader uses
PyTorch weights-only mode.

## Acknowledgments

We thank the Google TPU Research Cloud (TRC) program for providing the TPU
resources used in this research.

CaReNet builds on EfficientViM and the PyTorch Image Models (timm) training
code. This distribution retains the development repository's [Apache 2.0
license](LICENSE). See [NOTICE](NOTICE) for implementation credits.
