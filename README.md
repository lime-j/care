# CaRe · Critical Parameter Rectification for Efficient Visual Modeling

**Mingjia Li, Hongkun Xiong, Yuheng Shi, Hengxing Liu, Xiaojie Guo**

**CaReNet-M4 reaches 80.6% top-1 accuracy on ImageNet-1K with 19.6M parameters.**
During training, CaRe learns which entries of a convolution kernel to adjust.
A gate controls the correction for each weight.

$$
W = W_{\mathrm{base}} + W_{\mathrm{aux}} \odot \mathrm{Softplus}(W_{\mathrm{gate}})
$$

The gate depends only on the learned parameters. At deployment, `merge()`
folds the correction into a standard convolution, eliminating the gate and
auxiliary weights from the inference graph.

[CaRe layers](care/layers.py) · [CaReNet](care/model.py) · [Training recipe](configs/imagenet.yaml) · [Evaluation](#evaluate-and-export)

## ImageNet-1K results

At 256 × 256, extending the training schedule from 300 to 450 epochs raises
CaReNet-M4’s reported top-1 accuracy from 80.4% to 80.6%.

| Model | Input | Epochs | Top-1 (%) | Params (M) | Training script |
|---|---:|---:|---:|---:|---|
| CaReNet-M1 | 224 | 300 | 73.6 | 6.7 | [train_m1_224_300ep.sh](scripts/train_m1_224_300ep.sh) |
| CaReNet-M2 | 224 | 300 | 76.0 | 13.9 | [train_m2_224_300ep.sh](scripts/train_m2_224_300ep.sh) |
| CaReNet-M3 | 224 | 300 | 78.3 | 16.9 | [train_m3_224_300ep.sh](scripts/train_m3_224_300ep.sh) |
| CaReNet-M4 | 224 | 300 | 79.8 | 19.6 | [train_m4_224_300ep.sh](scripts/train_m4_224_300ep.sh) |
| CaReNet-M4 | 256 | 300 | 80.4 | 19.6 | [train_m4_256_300ep.sh](scripts/train_m4_256_300ep.sh) |
| CaReNet-M4 | 256 | 450 | 80.6 | 19.6 | [train_m4_256_450ep.sh](scripts/train_m4_256_450ep.sh) |

## Quick start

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

With Python 3.11, run `python -m pip install -e ".[train]"` to install the
training dependencies, including PyTorch 2.6.0 and torchvision 0.21.0.

Choose a script from the results table. Each script sets the model, input
resolution and schedule length. All six use the same [trainer](training/train.py)
and [ImageNet configuration](configs/imagenet.yaml).

### TPU v4-8

Install PyTorch/XLA, TensorFlow CPU and TensorFlow Datasets in your TPU
environment. Prepare the train and validation splits of `imagenet2012:5.1.0`
under the TFDS root. To train CaReNet-M4 at 256 × 256, run

```bash
bash scripts/train_m4_256_450ep.sh --xla /data/tfds
```

### CUDA and CPU

For ImageFolder, pass the directory containing `train/<class>/` and
`val/<class>/`. The default launcher uses four GPUs.

```bash
bash scripts/train_m1_224_300ep.sh /data/imagenet
```

For a CPU smoke test on a small dataset, run

```bash
NPROC_PER_NODE=1 BATCH_SIZE=2 OUTPUT_DIR=output/smoke \
  bash scripts/train_m1_224_300ep.sh /data/imagenet --force-cpu --workers 0 \
  --epochs 1 --warmup-epochs 0 --cooldown-epochs 0
```

Set `DRY_RUN=1` to preview a command. When changing the batch size, use
`--lr` to adjust the learning rate.

### Training recipe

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

The [scheduler](training/timm/scheduler/scheduler_factory.py) includes warmup
in the 300- or 450-epoch schedule and adds 10 cooldown epochs, for a total
of 310 or 460 epochs.

### Checkpoints and repeat runs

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

## Evaluate and export

The first command evaluates a training checkpoint and exports the merged
weights. The second evaluates the exported model.

```bash
python evaluate.py output/carenet_m1_224_300ep/best.pth.tar --model carenet_m1 \
  --val /data/imagenet/val --export m1-merged.pt
python evaluate.py m1-merged.pt --model carenet_m1 --val /data/imagenet/val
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
