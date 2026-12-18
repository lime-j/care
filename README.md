# CaRe · Critical Parameter Rectification for Efficient Visual Modeling

**Mingjia Li, Hongkun Xiong, Yuheng Shi, Hengxing Liu, Xiaojie Guo**

CaRe trains a correction for each convolution kernel. The gate depends only on
the parameters, so deployment needs one ordinary convolution per CaRe layer.

```text
W = W_base + W_aux * softplus(W_gate)
```

[CaReConv2d and merge](care/layers.py) · [CaReNet and Simple Attention](care/model.py) · [Checkpoint loading](care/checkpoint.py)

## Try it

Use Python 3.10+ and a PyTorch build for your device. From the repository root,
install with `python -m pip install -e ".[train]"`. For model use alone,
`python -m pip install -e .` requires only PyTorch at runtime.

```python
import torch
from care import CaReNet, merge

model = CaReNet("m1").eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    deployed = merge(model)
    torch.testing.assert_close(model(x), deployed(x))
    print(deployed(x).shape)  # [1, 1000]
```

The example uses random weights. Run `python -m unittest discover -s tests -v`
to check gradients, conversion, legacy checkpoint loading and all four variants.

## ImageNet-1K

Top-1 and paper parameter counts come from the paper. The last column counts
parameters in the converted 1,000-class model with all four heads.

| Model | Input | Epochs | Top-1 (%) | Paper (M) | Merged here (M) | Training script |
|---|---:|---:|---:|---:|---:|---|
| M1 | 224 | 300 | 73.6 | 6.7 | 6.673 | [train_m1_224_300ep.sh](scripts/train_m1_224_300ep.sh) |
| M2 | 224 | 300 | 76.0 | 13.9 | 13.898 | [train_m2_224_300ep.sh](scripts/train_m2_224_300ep.sh) |
| M3 | 224 | 300 | 78.3 | 16.9 | 16.593 | [train_m3_224_300ep.sh](scripts/train_m3_224_300ep.sh) |
| M4 | 224 | 300 | 79.8 | 19.6 | 19.503 | [train_m4_224_300ep.sh](scripts/train_m4_224_300ep.sh) |
| M4 | 256 | 300 | 80.4 | 19.6 | 19.503 | [train_m4_256_300ep.sh](scripts/train_m4_256_300ep.sh) |
| M4 | 256 | 450 | 80.6 | 19.6 | 19.503 | [train_m4_256_450ep.sh](scripts/train_m4_256_450ep.sh) |

The M3 and M4 count differences remain unresolved. The implementation keeps
the development model's dimensions and depths. All variants use state sizes
64, 32 and 16. Progressive Stage Fusion weights the three context heads and
the final spatial head by 0.2, 0.4, 0.6 and 0.8 respectively.

## Train a classifier

Use ImageFolder directories such as `/data/imagenet/train/n01440764/*.JPEG`
and `/data/imagenet/val/n01440764/*.JPEG` with identical class ordering.
The training script infers the class count.

Each row above links to a Bash launcher. Run one command per experiment.

```bash
bash scripts/train_m1_224_300ep.sh /data/imagenet/train
bash scripts/train_m2_224_300ep.sh /data/imagenet/train
bash scripts/train_m3_224_300ep.sh /data/imagenet/train
bash scripts/train_m4_224_300ep.sh /data/imagenet/train
bash scripts/train_m4_256_300ep.sh /data/imagenet/train
bash scripts/train_m4_256_450ep.sh /data/imagenet/train
```

The default is four local processes with 512 images each (2,048 total).
Each run writes a separate file such as `output/carenet_m1_224_300ep.pt`.
Set `OUTPUT_DIR` to a fresh directory for repeat runs. Paths are relative to
the caller. Extra trainer arguments go after the dataset path.

```bash
# Inspect the command without starting training.
DRY_RUN=1 bash scripts/train_m4_256_450ep.sh /data/imagenet/train

# Single device with a smaller batch. Learning rate stays fixed unless overridden.
NPROC_PER_NODE=1 BATCH_SIZE=32 bash scripts/train_m1_224_300ep.sh /data/imagenet/train --workers 2
```

The paper used TPU v4-8. This CPU/CUDA reference trainer uses AdamW, a peak
learning rate of 0.0025, 20 warmup epochs, cosine decay to 0.00002, 10 cooldown
epochs, gradient norm clipping at 0.02 and EMA decay of 0.9995. It counts warmup
and cooldown within the requested epochs. Weight decay of 0.05, RandAugment
and the validation crop ratio of 0.875 are reference defaults. The full TPU
recipe and ImageNet accuracy have not been reproduced with this trainer.
Each epoch replaces the output with the latest model and EMA weights.

### Optional TPU launch with the development fork

With an existing PyTorch/XLA environment and a compatible `timm-pjrt` checkout
(see [NOTICE](NOTICE) for the revision), pass `--xla` before the TFDS data
root. The six launchers use the fork's registered `Efficientgvi_M1` through
`Efficientgvi_M4` models. The fork and ImageNet data are external dependencies.

```bash
export TIMM_PJRT_DIR=/path/to/timm-pjrt
bash scripts/train_m4_256_450ep.sh --xla /data/tfds
```

These commands reconstruct the paper settings. The original per-model job
commands were unavailable. The XLA augmentation flags, warmup LR and AdamW
options follow the EfficientGRep-M1 comparison run in fork commit `c881e1a`.
The fork enables MESA with EMA by default. Append `--disable-mesa` to turn it
off. The standalone trainer uses a simpler augmentation pipeline and omits MESA.
The fork adds 10 cooldown epochs after its cosine schedule, so the launchers
pass 290 or 440 to reach 300 or 450 total. Append `--epochs 300` or
`--epochs 450` if the desired total includes 10 additional epochs.

## Evaluate and export

Bring a checkpoint. This release contains classification code only and ships
without pretrained weights or downstream detection configurations.

```bash
python evaluate.py output/carenet_m1_224_300ep.pt --model m1 --val /data/imagenet/val --export m1-merged.pt
python evaluate.py m1-merged.pt --model m1 --val /data/imagenet/val
```

Use a fresh export path. Set `--classes` for a custom classifier and
`--size 256` for 256-pixel evaluation. The exported file holds a plain state
dict. Load either format with `care.checkpoint.load_model(path, "m1")`.

The loader prefers `state_dict_ema` and accepts `state_dict` or raw tensors.
Use `--no-ema` to select regular weights. The loader uses PyTorch's weights-only
mode. For older checkpoints containing custom Python objects, supply a
tensor-only state dict.

In legacy EfficientGVI snapshots, `p1`, `p2` and `p3` are the auxiliary,
gate and base parameters. By default, conversion recomputes the kernel from
these tensors. Historical evaluation read a cached `weight` buffer, which can
differ after an optimizer or EMA update. Use `--cached` to evaluate or export
those stored kernels exactly. Keep the training checkpoint for further training.

## Acknowledgments

CaReNet builds on EfficientViM and the PyTorch Image Models (timm) training
code. This distribution retains the development repository's [Apache 2.0
license](LICENSE). See [NOTICE](NOTICE) for implementation credits.
