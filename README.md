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

**Reproduction status.** The six launchers run the bundled development trainer.
The original per-run argument files are still missing. The settings marked
provisional in [configs/imagenet.yaml](configs/imagenet.yaml) have not been
verified against the runs behind this table. The reported accuracy has not
been reproduced with these launchers.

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

## Training

Run from a clone with the training dependencies installed. Both backends
use [the same trainer](training/train.py) and the original
[EfficientGVI models](training/timm/models/efficientgvi.py). The compact
`care` package is for integration and deployment. The previous simplified
training loop has been removed.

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

The paper specifies a global batch of 2,048 (4 × 512), AdamW, peak LR
0.0025, cosine decay to 0.00002, 20 warmup epochs, 10 cooldown epochs,
gradient norm clipping at 0.02 and EMA decay 0.9995.

**Epoch accounting.** The launchers pass 300 or 450 as the cosine schedule
length. The [development scheduler](training/timm/scheduler/scheduler_factory.py)
adds 10 cooldown epochs, producing **310 or 460 total passes**. This interpretation
follows the comparison command in development commit `c881e1a`. The paper lists
300 and 450 epochs. The original run logs are needed to resolve the difference.

**Unverified settings.** The comparison command was for EfficientGRep-M1.
It supplies the provisional weight decay, optimizer parameters, warmup LR,
Mixup, CutMix, RandAugment, label smoothing and random erasing settings.
The fork enables MESA with EMA by default, starting at zero-based epoch
`int(0.25 * epochs)`. Append `--disable-mesa` to disable it. The use of MESA in
each reported run remains unconfirmed.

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
`args.yaml`. This replaces the provisional configuration, including the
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
python evaluate.py output/carenet_m1_224_300ep/best.pth.tar --model m1 \
  --val /data/imagenet/val --export m1-merged.pt
python evaluate.py m1-merged.pt --model m1 --val /data/imagenet/val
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

CaReNet builds on EfficientViM and the PyTorch Image Models (timm) training
code. This distribution retains the development repository's [Apache 2.0
license](LICENSE). See [NOTICE](NOTICE) for implementation credits.
