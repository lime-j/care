#!/usr/bin/env python3
"""High-performance single-GPU & multi-GPU DDP ImageNet-1K trainer for CaReNet.

Supports:
- 1 GPU or N-GPU DDP (torchrun --standalone --nproc_per_node=N)
- Fused Triton/CUDA CaReNet operators (care.ops.optimize_carenet)
- BF16 NHWC (channels_last) + CUDA Graph capture (with DDP gradient-allreduce overlap!)
- Official full-res ImageNet-1K binary loader (exact timm RandomResizedCrop + RandAugment)
  paired with GPU Triton Normalize + FusedRandomErasing + Mixup/CutMix
- Legacy 256x256 GPU-augmented mode (--data-mode gpu_256)
- Separate student and EMA BatchNorm histories across accumulation slots, reduced at epoch end
- Native CaReNet checkpoint format with cached EMA kernels for MESA and evaluation

For two GPUs and four batches of 512, use --batch-size 2048 --grad-accum 2
--data-mode dali_gpu_pil --precision fp32. Use --no-tf32 for IEEE FP32 matmuls
and --accum-bn sequential to reproduce the old shared BN history.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import gc
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import yaml

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRAINING))

import timm
from timm.models.carenet import CaReConv2d, LayerNorm2D
from timm.optim.optim_factory import param_groups_weight_decay

from care.ops import FastModelEmaV2, optimize_carenet
from care.ops.gpu_aug import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    DALIFullResTrainLoader,
    DALIGPUPILTrainLoader,
    GPUImageNetAugment,
    GPUOfficialBatchAugment,
    HybridDALIPILRandAugLoader,
    IndexedBinaryTrainLoader,
    IndexedBinaryValLoader,
    OfficialFullResSharedLoader,
    build_official_train_loader,
)
from care.ops.gpu_pil_randaug import GPUPILRandAugment
from care.ops.replica_bn import BatchNormReplicas


def cosine_lr_for_epoch(
    epoch: int,
    base_lr: float,
    min_lr: float,
    warmup_lr: float,
    warmup_epochs: int,
    t_initial: int,
) -> float:
    """Exact match to timm CosineLRScheduler(t_in_epochs=True, cycle_limit=1)."""
    if epoch < warmup_epochs:
        return warmup_lr + epoch * (base_lr - warmup_lr) / float(warmup_epochs)
    if epoch < t_initial:
        return min_lr + 0.5 * (base_lr - min_lr) * (
            1.0 + math.cos(math.pi * float(epoch) / float(t_initial))
        )
    return min_lr


def soft_target_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return torch.sum(-targets * F.log_softmax(logits.float(), dim=-1), dim=-1).mean()


@torch.no_grad()
def distribute_bn_reduce(model: nn.Module, distributed: bool):
    """Exact match to official configs/imagenet.yaml dist_bn='reduce'."""
    if not distributed:
        return
    for name, buf in model.named_buffers(recurse=True):
        if ("running_mean" in name) or ("running_var" in name):
            dist.all_reduce(buf, op=dist.ReduceOp.AVG)


@torch.inference_mode()
def evaluate_val(
    model: nn.Module,
    val_loader: IndexedBinaryValLoader,
    device: torch.device,
    distributed: bool = False,
    precision: str = "bf16",
) -> dict[str, float]:
    model.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    inv_std = 1.0 / torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    use_bf16 = precision == "bf16"
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    total = 0.0
    top1_correct = 0.0
    top5_correct = 0.0
    loss_sum = 0.0

    for imgs_u8, labels in val_loader:
        x = imgs_u8.to(device=device, non_blocking=True).permute(0, 3, 1, 2).to(torch.float32)
        x.mul_(1.0 / 255.0).sub_(mean).mul_(inv_std)
        x = x.to(dtype=compute_dtype, memory_format=torch.channels_last)
        y = labels.to(device=device, non_blocking=True)

        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
        with ctx:
            logits = model(x)
        logits_f = logits.float()
        loss_sum += F.cross_entropy(logits_f, y, reduction="sum").item()
        _, pred5 = logits_f.topk(5, dim=1, largest=True, sorted=True)
        correct = pred5.eq(y.view(-1, 1))
        top1_correct += correct[:, :1].sum().item()
        top5_correct += correct.sum().item()
        total += float(y.shape[0])

    if distributed:
        stats = torch.tensor(
            [loss_sum, top1_correct, top5_correct, total],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        loss_sum, top1_correct, top5_correct, total = stats.tolist()

    return {
        "loss": loss_sum / max(total, 1.0),
        "top1": 100.0 * top1_correct / max(total, 1.0),
        "top5": 100.0 * top5_correct / max(total, 1.0),
        "total": int(round(total)),
    }


def save_checkpoint(
    path: Path,
    raw_model: nn.Module,
    ema: FastModelEmaV2,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_top1: float,
    args_dict: dict,
):
    tmp = path.with_suffix(".tmp")
    opt_sd = optimizer.state_dict()
    for pg in opt_sd["param_groups"]:
        if torch.is_tensor(pg["lr"]):
            pg["lr"] = float(pg["lr"].item())
    payload = {
        "epoch": epoch,
        "model": {k: v.cpu() for k, v in raw_model.state_dict().items()},
        "model_ema": {k: v.cpu() for k, v in ema.module.state_dict().items()},
        "optimizer": opt_sd,
        "best_top1": best_top1,
        "train_cfg": args_dict,
    }
    with open(tmp, "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def make_step_fn(
    train_model: nn.Module,
    raw_model: nn.Module,
    ema: FastModelEmaV2,
    optimizer: torch.optim.Optimizer,
    static_x: torch.Tensor,
    static_target: torch.Tensor,
    clip_grad: float,
    mesa_active: bool,
    mesa_scale: float,
    precision: str = "bf16",
    grad_accum: int = 1,
    is_final_micro: bool = True,
    bn_replicas: BatchNormReplicas | None = None,
):
    use_bf16 = precision == "bf16"
    inv_accum = 1.0 / float(max(1, grad_accum))

    def step_fn() -> torch.Tensor:
        if grad_accum <= 1:
            optimizer.zero_grad(set_to_none=False)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
        # Non-final micro-steps bypass DDP reducer hooks and accumulate directly into DDP param.grad buckets
        fwd_model = train_model if is_final_micro else raw_model
        with ctx:
            out = fwd_model(static_x)
            loss = soft_target_ce(out, static_target)
            if mesa_active:
                with torch.no_grad():
                    ema_out = ema.module(static_x)
                ema_target = torch.softmax(ema_out.float().detach(), dim=-1)
                loss = loss + mesa_scale * soft_target_ce(out, ema_target)
            scaled_loss = loss * inv_accum if grad_accum > 1 else loss
        scaled_loss.backward()
        if is_final_micro:
            if clip_grad > 0.0:
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), clip_grad)
            optimizer.step()
            # The Softplus TPU model caches the kernel used in the forward
            # pass. Average that buffer independently of the updated branches.
            ema.update(raw_model)
            if grad_accum > 1:
                optimizer.zero_grad(set_to_none=False)
        if bn_replicas is not None:
            bn_replicas.advance(is_final_micro)
        return scaled_loss.detach()

    return step_fn


def capture_train_graph(
    train_model: nn.Module,
    raw_model: nn.Module,
    ema: FastModelEmaV2,
    optimizer: torch.optim.Optimizer,
    static_x: torch.Tensor,
    static_target: torch.Tensor,
    clip_grad: float,
    mesa_active: bool,
    mesa_scale: float,
    distributed: bool = False,
    first_capture: bool = True,
    precision: str = "bf16",
    compute_stream: torch.cuda.Stream | None = None,
    grad_accum: int = 1,
    bn_replicas: BatchNormReplicas | None = None,
) -> tuple[torch.cuda.CUDAGraph | None, torch.Tensor | None, torch.cuda.CUDAGraph, torch.Tensor]:
    """Capture the full training step (+ optional accum micro-step graph sharing the same memory pool)."""
    train_model.train()
    ema.module.eval()

    accum_fn = (
        make_step_fn(
            train_model,
            raw_model,
            ema,
            optimizer,
            static_x,
            static_target,
            clip_grad,
            mesa_active,
            mesa_scale,
            precision=precision,
            grad_accum=grad_accum,
            is_final_micro=False,
            bn_replicas=bn_replicas,
        )
        if grad_accum > 1
        else None
    )
    step_fn = make_step_fn(
        train_model,
        raw_model,
        ema,
        optimizer,
        static_x,
        static_target,
        clip_grad,
        mesa_active,
        mesa_scale,
        precision=precision,
        grad_accum=grad_accum,
        is_final_micro=True,
        bn_replicas=bn_replicas,
    )

    saved_model = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
    saved_ema = {k: v.detach().cpu().clone() for k, v in ema.module.state_dict().items()}
    had_opt_state = len(optimizer.state) > 0
    saved_opt = copy.deepcopy(optimizer.state_dict()) if had_opt_state else None

    # DDP requires >= 11 warmup iters on the capture side stream before first CUDAGraph capture
    n_warmup = 11 if (distributed and first_capture) else 3
    s = compute_stream if compute_stream is not None else torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        optimizer.zero_grad(set_to_none=False)
        for _ in range(n_warmup):
            if accum_fn is not None:
                for _ in range(grad_accum - 1):
                    _ = accum_fn()
            _ = step_fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Restore exact pre-warmup weights, buffers, and optimizer state (zero training perturbation)
    raw_model.load_state_dict(saved_model)
    ema.module.load_state_dict(saved_ema)
    if bn_replicas is not None:
        # Graph capture only happens at epoch boundaries, with reduced buffers.
        bn_replicas.reset()
    if had_opt_state:
        lr_ref = optimizer.param_groups[0]["lr"]
        optimizer.load_state_dict(saved_opt)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_ref
    else:
        for st in optimizer.state.values():
            for v in st.values():
                if torch.is_tensor(v):
                    v.zero_()
    del saved_model, saved_ema, saved_opt

    with torch.cuda.stream(s):
        optimizer.zero_grad(set_to_none=False)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    # Release default-pool cached warmup blocks BEFORE allocating the private CUDAGraph pool
    gc.collect()
    torch.cuda.empty_cache()

    if distributed:
        dist.barrier()

    graph_accum = None
    static_loss_accum = None
    graph_step = torch.cuda.CUDAGraph()
    if accum_fn is not None:
        graph_accum = torch.cuda.CUDAGraph()
        with torch.cuda.stream(s):
            with torch.cuda.graph(graph_accum, stream=s):
                static_loss_accum = accum_fn()
            with torch.cuda.graph(graph_step, pool=graph_accum.pool(), stream=s):
                static_loss_step = step_fn()
    else:
        with torch.cuda.stream(s):
            with torch.cuda.graph(graph_step, stream=s):
                static_loss_step = step_fn()

    if distributed:
        torch.cuda.synchronize()
        dist.barrier()

    return graph_accum, static_loss_accum, graph_step, static_loss_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="carenet_m1")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=2048, help="Global batch size across all GPUs (and grad_accum micro-steps)")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-steps per optimizer step")
    parser.add_argument(
        "--accum-bn", choices=["replica", "sequential"], default="replica",
        help="Separate student and teacher BN histories per accumulation slot, or reuse the old sequential history.",
    )
    parser.add_argument("--val-batch-size", type=int, default=512, help="Per-GPU validation batch size")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--cooldown-epochs", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--warmup-lr", type=float, default=2e-6)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--clip-grad", type=float, default=0.02)
    parser.add_argument("--ema-decay", type=float, default=0.9995)
    parser.add_argument("--mesa-start-epoch", type=int, default=None)
    parser.add_argument("--mesa-scale", type=float, default=1.0)
    parser.add_argument("--disable-mesa", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-mode",
        choices=["dali_fullres", "dali_gpu_pil", "dali_pil_randaug", "official_fullres", "gpu_256"],
        default="dali_fullres",
        help="dali_fullres uses DALI, dali_gpu_pil uses DALI decode and PIL-style GPU RandAugment, dali_pil_randaug uses CPU PIL after DALI, official_fullres uses PIL, gpu_256 uses 256px inputs.",
    )
    parser.add_argument("--workers", type=int, default=8, help="DALI threads or CPU loader workers per GPU")
    parser.add_argument("--pil-workers", type=int, default=10, help="PIL RandAugment spawn workers per GPU for dali_pil_randaug mode")
    parser.add_argument("--decode-threads", type=int, default=12, help="Threads for gpu_256 / val loader")
    parser.add_argument("--aug-chunk-size", type=int, default=512, help="Chunk size for gpu_256 mode")
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16", help="BF16 autocast or FP32 tensors")
    parser.add_argument(
        "--tf32", action=argparse.BooleanOptionalAction, default=True,
        help="Allow TF32 for FP32 matmul, cuDNN convolution and Triton attention (default on).",
    )
    parser.add_argument("--ra-mstd", type=float, default=0.5, help="RandAugment magnitude std for DALI mode")
    parser.add_argument("--no-posterize-increasing", action="store_true", help="Use DALI legacy posterize (8,4) instead of timm PosterizeIncreasing (4,0)")
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="Steps/epoch override. Default (None) matches official TFDS ParserTfds rounding (632 for ImageNet-1K @ bs=2048); set 0 for exact drop_last (625).",
    )
    parser.add_argument(
        "--bn-group-size",
        type=int,
        default=-1,
        help="Ghost BN sub-batch size (-1=auto 512 when local_bs > 512 and divisible by 512, 0=disable).",
    )
    parser.add_argument(
        "--mixup-group-size",
        type=int,
        default=-1,
        help="Split-group Mixup/CutMix size (-1=auto 512 when local_bs > 512 and divisible by 512, 0=disable).",
    )
    parser.add_argument("--fold-eval-bn", action="store_true", help="Enable on-the-fly eval-mode Conv+BN weight folding (default off; Triton fused BN+ReLU is faster on sm_80)")
    parser.add_argument("--triton-dwconv", action="store_true", help="Use Triton NHWC 3x3 depthwise conv instead of cuDNN")
    parser.add_argument("--no-async-aug", action="store_true", help="Disable async aug_stream 1-step lookahead overlap")
    parser.add_argument("--no-pil-shm-loader", action="store_true", help="Use standard PyTorch DataLoader instead of SharedMemory ring loader for official_fullres")
    parser.add_argument("--pil-shm-slots", type=int, default=6, help="Number of ring-buffer slots for OfficialFullResSharedLoader")
    parser.add_argument("--pil-shm-chunk", type=int, default=32, help="Images per worker chunk for OfficialFullResSharedLoader")
    parser.add_argument("--dali-prefetch", type=int, default=4, help="DALI prefetch queue depth")
    parser.add_argument(
        "--dali-hot-bytes", type=int, default=64_000_000_000,
        help="Prefix of the first data file to keep cacheable in dali_gpu_pil mode. "
             "Set at least the file size to use mmap throughout on high-memory hosts.",
    )
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture (eager DDP)")
    parser.add_argument("--val-base-interval", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--max-epochs", type=int, default=None, help="Cap total epochs (for smoke tests)")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    if args.grad_accum < 1:
        parser.error("--grad-accum must be positive")
    if args.dali_hot_bytes < 0:
        parser.error("--dali-hot-bytes cannot be negative")
    if args.resume is not None and not args.resume.is_file():
        parser.error(f"Missing resume checkpoint {args.resume}")

    # Distributed initialization (auto-detected from torchrun env)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    is_primary = rank == 0

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if distributed:
        dist.init_process_group(backend="nccl", device_id=device)

    grad_accum = args.grad_accum
    if args.batch_size % (world_size * grad_accum) != 0:
        raise ValueError(
            f"Global batch_size={args.batch_size} must be divisible by world_size*grad_accum={world_size*grad_accum}"
        )
    local_bs = args.batch_size // (world_size * grad_accum)
    if distributed and args.data_mode == "gpu_256":
        raise ValueError("Distributed training requires --data-mode dali_fullres or official_fullres")

    total_epochs = args.epochs + args.cooldown_epochs
    if args.max_epochs is not None:
        total_epochs = min(total_epochs, args.max_epochs)
    mesa_start_epoch = (
        args.mesa_start_epoch if args.mesa_start_epoch is not None else int(0.25 * args.epochs)
    )

    # Identical base seed for model init across ranks; distinct aug RNG per rank later
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.backends.cudnn.allow_tf32 = args.tf32

    bn_group_size = (
        512 if (args.bn_group_size < 0 and local_bs > 512 and local_bs % 512 == 0)
        else max(0, args.bn_group_size)
    )
    mixup_group_size = (
        512 if (args.mixup_group_size < 0 and local_bs > 512 and local_bs % 512 == 0)
        else max(0, args.mixup_group_size)
    )
    fold_eval_bn = args.fold_eval_bn
    async_aug = not args.no_async_aug and args.data_mode != "gpu_256"

    args_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    args_dict["world_size"] = world_size
    args_dict["grad_accum"] = grad_accum
    args_dict["local_batch_size"] = local_bs
    args_dict["resolved_bn_group_size"] = bn_group_size
    args_dict["resolved_mixup_group_size"] = mixup_group_size
    if is_primary:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "args.yaml").write_text(yaml.safe_dump(args_dict, sort_keys=False))
    if distributed:
        dist.barrier()

    # Build CaReNet with fused Triton/CUDA operators in channels_last
    raw_model = timm.create_model(args.model).to(device)
    optimize_carenet(
        raw_model,
        use_gemm_1x1=True,
        use_fused_bn_relu=True,
        use_triton_dwconv=args.triton_dwconv,
        bn_group_size=bn_group_size,
        fold_eval_bn=fold_eval_bn,
    )
    raw_model = raw_model.to(memory_format=torch.channels_last)
    # LayerNorm, 1x1 and depthwise kernels are contiguous in both formats.
    # Match the contiguous singleton strides produced by their backward ops
    # before DDP constructs its gradient bucket views.
    for module in raw_model.modules():
        if isinstance(module, LayerNorm2D) or (
            isinstance(module, (CaReConv2d, nn.Conv2d)) and module.weight.is_contiguous()
        ):
            module.to(memory_format=torch.contiguous_format)
    ema = FastModelEmaV2(raw_model, decay=args.ema_decay)

    # Capturable fused AdamW with 0-d CUDA tensor lr for zero-recapture CUDA Graphs
    param_groups = param_groups_weight_decay(raw_model, weight_decay=args.weight_decay)
    lr_tensor = torch.tensor(args.warmup_lr, device=device, dtype=torch.float32)
    for pg in param_groups:
        pg["lr"] = lr_tensor
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=lr_tensor,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=True,
        capturable=True,
    )

    start_epoch = 0
    best_top1 = 0.0
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        ema.module.load_state_dict(ckpt["model_ema"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr_tensor
        start_epoch = int(ckpt["epoch"]) + 1
        best_top1 = float(ckpt.get("best_top1", 0.0))
        if is_primary:
            print(
                f"[Resume] Loaded {args.resume} -> resuming at epoch {start_epoch}, best_top1={best_top1:.3f}%",
                flush=True,
            )

    # Dedicated non-default compute stream avoids CUDA legacy stream-0 serialization with DALI
    compute_stream = torch.cuda.Stream(device=device)
    if distributed:
        # Ensure identical initial weights/buffers across all ranks before wrapping DDP
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)
        for b in raw_model.buffers():
            dist.broadcast(b.data, src=0)
        for p in ema.module.parameters():
            dist.broadcast(p.data, src=0)
        for b in ema.module.buffers():
            dist.broadcast(b.data, src=0)
        dist.barrier()
        # Eager backward and graph replay both run on the same side stream.
        compute_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(compute_stream):
            train_model = DDP(
                raw_model,
                device_ids=[local_rank],
                output_device=local_rank,
                broadcast_buffers=False,
            )
        torch.cuda.current_stream().wait_stream(compute_stream)
    else:
        train_model = raw_model

    bn_replicas = (
        BatchNormReplicas(raw_model, ema, grad_accum)
        if grad_accum > 1 and args.accum_bn == "replica" else None
    )

    # Resolve optimizer steps/epoch first (aligned to global_bs = local_bs * world_size * grad_accum)
    # Then multiply by grad_accum for the micro-batch loader!
    from care.ops.gpu_aug import tfds_steps_per_epoch

    train_lbls_meta = np.load(args.data_dir / "train_labels.npy", mmap_mode="r")
    num_train_meta = int(len(train_lbls_meta))
    del train_lbls_meta
    if args.steps_per_epoch is None:
        opt_steps_per_epoch = tfds_steps_per_epoch(num_train_meta, args.batch_size)
    elif args.steps_per_epoch <= 0:
        opt_steps_per_epoch = max(1, num_train_meta // args.batch_size)
    else:
        opt_steps_per_epoch = int(args.steps_per_epoch)
    loader_micro_steps = opt_steps_per_epoch * grad_accum

    # Build train/val loaders
    train_sampler = None
    train_loader = None
    pil_shm_loader = None
    hybrid_loader = None
    legacy_train_loader = None
    dali_train_loader = None
    dali_gpu_pil_loader = None
    gpu_pil_ra = None
    if args.data_mode == "dali_gpu_pil":
        dali_gpu_pil_loader = DALIGPUPILTrainLoader(
            args.data_dir,
            split="train",
            local_batch_size=local_bs,
            rank=rank,
            world_size=world_size,
            device_id=local_rank,
            img_size=args.img_size,
            num_threads=args.workers,
            seed=args.seed,
            start_epoch=start_epoch,
            prefetch_queue_depth=args.dali_prefetch,
            steps_per_epoch=loader_micro_steps,
            hot_p0_bytes=args.dali_hot_bytes,
        )
        num_train_imgs = dali_gpu_pil_loader.num_samples
        steps_per_epoch = len(dali_gpu_pil_loader)
        gpu_pil_ra = GPUPILRandAugment(
            device=device,
            num_layers=2,
            magnitude=9.0,
            magnitude_std=args.ra_mstd,
            prob=0.5,
            fill_rgb=tuple(min(255, round(255 * x)) for x in IMAGENET_MEAN),
            translate_pct=0.45,
            seed=args.seed + rank * 7919 + start_epoch * 1009 + 31337,
        )
        gpu_aug = GPUOfficialBatchAugment(
            device=device,
            img_size=args.img_size,
            num_classes=1000,
            re_prob=0.25,
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            mixup_switch_prob=0.5,
            label_smoothing=0.1,
            seed=args.seed + rank * 9973 + start_epoch * 1009,
            mixup_group_size=mixup_group_size,
        )
    elif args.data_mode == "dali_fullres":
        dali_train_loader = DALIFullResTrainLoader(
            args.data_dir,
            split="train",
            local_batch_size=local_bs,
            rank=rank,
            world_size=world_size,
            device_id=local_rank,
            img_size=args.img_size,
            num_threads=args.workers,
            seed=args.seed,
            start_epoch=start_epoch,
            prefetch_queue_depth=args.dali_prefetch,
            posterize_increasing=not args.no_posterize_increasing,
            ra_mstd=args.ra_mstd,
            steps_per_epoch=loader_micro_steps,
        )
        num_train_imgs = dali_train_loader.num_samples
        steps_per_epoch = len(dali_train_loader)
        gpu_aug = GPUOfficialBatchAugment(
            device=device,
            img_size=args.img_size,
            num_classes=1000,
            re_prob=0.25,
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            mixup_switch_prob=0.5,
            label_smoothing=0.1,
            seed=args.seed + rank * 9973 + start_epoch * 1009,
            mixup_group_size=mixup_group_size,
        )
    elif args.data_mode == "dali_pil_randaug":
        hybrid_loader = HybridDALIPILRandAugLoader(
            args.data_dir,
            split="train",
            local_batch_size=local_bs,
            rank=rank,
            world_size=world_size,
            device_id=local_rank,
            img_size=args.img_size,
            dali_threads=args.workers,
            pil_workers=args.pil_workers,
            seed=args.seed,
            start_epoch=start_epoch,
            auto_augment="rand-m9-mstd0.5-inc1",
            prefetch_queue_depth=args.dali_prefetch,
            steps_per_epoch=loader_micro_steps,
            num_slots=args.pil_shm_slots,
            chunk_size=args.pil_shm_chunk,
        )
        num_train_imgs = hybrid_loader.num_samples
        steps_per_epoch = len(hybrid_loader)
        gpu_aug = GPUOfficialBatchAugment(
            device=device,
            img_size=args.img_size,
            num_classes=1000,
            re_prob=0.25,
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            mixup_switch_prob=0.5,
            label_smoothing=0.1,
            seed=args.seed + rank * 9973 + start_epoch * 1009,
            mixup_group_size=mixup_group_size,
        )
    elif args.data_mode == "official_fullres":
        if not args.no_pil_shm_loader:
            pil_shm_loader = OfficialFullResSharedLoader(
                args.data_dir,
                local_batch_size=local_bs,
                rank=rank,
                world_size=world_size,
                img_size=args.img_size,
                num_workers=args.workers,
                seed=args.seed,
                auto_augment="rand-m9-mstd0.5-inc1",
                steps_per_epoch=loader_micro_steps,
                num_slots=args.pil_shm_slots,
                chunk_size=args.pil_shm_chunk,
            )
            num_train_imgs = pil_shm_loader.num_samples
            steps_per_epoch = len(pil_shm_loader)
        else:
            train_loader, train_sampler, num_train_imgs = build_official_train_loader(
                args.data_dir,
                local_batch_size=local_bs,
                rank=rank,
                world_size=world_size,
                img_size=args.img_size,
                num_workers=args.workers,
                seed=args.seed,
                auto_augment="rand-m9-mstd0.5-inc1",
                steps_per_epoch=loader_micro_steps,
            )
            steps_per_epoch = len(train_loader)
        gpu_aug = GPUOfficialBatchAugment(
            device=device,
            img_size=args.img_size,
            num_classes=1000,
            re_prob=0.25,
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            mixup_switch_prob=0.5,
            label_smoothing=0.1,
            seed=args.seed + rank * 9973 + start_epoch * 1009,
            mixup_group_size=mixup_group_size,
        )
    else:
        legacy_train_loader = IndexedBinaryTrainLoader(
            args.data_dir,
            split="train",
            batch_size=local_bs,
            img_size=256,
            num_threads=args.decode_threads,
            seed=args.seed,
        )
        num_train_imgs = legacy_train_loader.num_samples
        # The legacy loader drops the incomplete global batch.
        opt_steps_per_epoch = len(legacy_train_loader) // grad_accum
        if args.steps_per_epoch is not None and args.steps_per_epoch > 0:
            opt_steps_per_epoch = min(opt_steps_per_epoch, args.steps_per_epoch)
        if not opt_steps_per_epoch:
            raise ValueError("gpu_256 requires at least one full global batch")
        steps_per_epoch = opt_steps_per_epoch * grad_accum
        legacy_train_loader.num_batches = steps_per_epoch
        gpu_aug = GPUImageNetAugment(
            device=device,
            img_size=args.img_size,
            src_size=256,
            num_classes=1000,
            chunk_size=args.aug_chunk_size,
            out_dtype=torch.bfloat16 if args.precision == "bf16" else torch.float32,
        )

    val_loader = IndexedBinaryValLoader(
        args.data_dir,
        split="val",
        batch_size=args.val_batch_size,
        img_size=args.img_size,
        crop_pct=0.9,
        num_threads=max(4, args.decode_threads // max(world_size, 1)),
        rank=rank,
        world_size=world_size,
    )

    compute_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    param_count = sum(p.numel() for p in raw_model.parameters())
    if is_primary:
        pil_pin = getattr(hybrid_loader or pil_shm_loader, "_is_pinned", None)
        print(
            f"[Init] {args.model} | train_params={param_count/1e6:.2f}M "
            f"| global_bs={args.batch_size} ({local_bs} x {world_size} GPUs x {grad_accum} accum) "
            f"| data_mode={args.data_mode} | precision={args.precision} | cuda_graph={not args.no_cuda_graph} "
            f"| tf32={args.tf32} | accum_bn={args.accum_bn} | bn_grp={bn_group_size} "
            f"| mix_grp={mixup_group_size} | fold_eval_bn={fold_eval_bn} "
            f"| async_aug={async_aug} | pil_shm_pin={pil_pin} "
            f"| opt_steps/ep={opt_steps_per_epoch} (micro={steps_per_epoch}) | total_epochs={total_epochs} "
            f"| mesa_start={mesa_start_epoch} | train_imgs={num_train_imgs} | val_imgs={val_loader.num_samples}",
            flush=True,
        )

    # Pre-allocate static input/target tensors ONCE (+ staging buffers for async aug_stream overlap)
    # Graph warmup runs real optimizer steps before restoring the checkpoint.
    # Give it finite inputs on both initial capture and the MESA transition.
    static_x = torch.empty(
        (local_bs, 3, args.img_size, args.img_size),
        device=device,
        dtype=compute_dtype,
        memory_format=torch.channels_last,
    ).zero_()
    static_target = torch.full((local_bs, 1000), 0.001, device=device, dtype=torch.float32)
    aug_stream = torch.cuda.Stream(device=device) if async_aug else None
    staging_x = (
        torch.empty_like(static_x) if async_aug else static_x
    )
    staging_target = (
        torch.empty_like(static_target) if async_aug else static_target
    )

    summary_path = args.output_dir / "summary.csv"
    if is_primary and not summary_path.exists():
        with open(summary_path, "w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "epoch",
                    "lr",
                    "train_loss",
                    "train_img_s",
                    "ema_loss",
                    "ema_top1",
                    "ema_top5",
                    "base_top1",
                    "epoch_sec",
                    "vram_gb",
                ]
            )

    graph_accum = None
    static_loss_accum = None
    train_graph = None
    static_loss = None
    graph_mesa_state = None
    first_capture = True
    eager_accum_fn = None
    eager_step_fn = None

    def _iter_batches(epoch):
        if args.data_mode == "dali_gpu_pil":
            yield from dali_gpu_pil_loader.iter_epoch(
                cuda_stream=aug_stream if async_aug else compute_stream
            )
        elif args.data_mode == "dali_fullres":
            for b_imgs, b_lbls in dali_train_loader.iter_epoch(
                cuda_stream=aug_stream if async_aug else compute_stream
            ):
                yield b_imgs, b_lbls, None
        elif legacy_train_loader is not None:
            yield from legacy_train_loader.iter_epoch(epoch)
        elif hybrid_loader is not None:
            yield from hybrid_loader.iter_epoch()
        elif pil_shm_loader is not None:
            yield from pil_shm_loader.iter_epoch(epoch)
        else:
            train_sampler.set_epoch(epoch)
            for b_imgs, b_lbls in train_loader:
                yield b_imgs, b_lbls, None

    if async_aug:
        aug_done = torch.cuda.Event()
        copy_done = torch.cuda.Event()

        def _prepare_async(batch_tuple):
            b_imgs, b_lbls, rel_fn = batch_tuple
            with torch.cuda.stream(aug_stream):
                aug_stream.wait_event(copy_done)
                if gpu_pil_ra is not None:
                    gpu_pil_ra.apply_inplace(b_imgs)
                gpu_aug.augment_into(
                    b_imgs, b_lbls, staging_x, staging_target, mixup_enabled=True
                )
                if rel_fn is not None:
                    rel_fn(cuda_stream=aug_stream)
                aug_done.record(aug_stream)

    train_start_wall = time.perf_counter()

    try:
        for epoch in range(start_epoch, total_epochs):
            epoch_t0 = time.perf_counter()
            ep_lr = cosine_lr_for_epoch(
                epoch,
                args.lr,
                args.min_lr,
                args.warmup_lr,
                args.warmup_epochs,
                args.epochs,
            )
            with torch.cuda.stream(compute_stream):
                lr_tensor.fill_(ep_lr)

            mesa_active = (not args.disable_mesa) and (epoch >= mesa_start_epoch)
            if not args.no_cuda_graph:
                if train_graph is None or graph_mesa_state != mesa_active:
                    if train_graph is not None:
                        if distributed:
                            torch.cuda.synchronize()
                            dist.barrier()
                        del graph_accum, static_loss_accum, train_graph, static_loss
                        graph_accum = None
                        static_loss_accum = None
                        train_graph = None
                        static_loss = None
                        gc.collect()
                        torch.cuda.empty_cache()
                    if is_primary:
                        print(
                            f"[Graph] Capturing local_bs={local_bs} x {grad_accum} accum (global={args.batch_size}) "
                            f"CUDAGraph (mesa={mesa_active}, ddp={distributed}) at epoch {epoch}...",
                            flush=True,
                        )
                    graph_accum, static_loss_accum, train_graph, static_loss = capture_train_graph(
                        train_model,
                        raw_model,
                        ema,
                        optimizer,
                        static_x,
                        static_target,
                        args.clip_grad,
                        mesa_active,
                        args.mesa_scale,
                        distributed=distributed,
                        first_capture=first_capture,
                        precision=args.precision,
                        compute_stream=compute_stream,
                        grad_accum=grad_accum,
                        bn_replicas=bn_replicas,
                    )
                    graph_mesa_state = mesa_active
                    first_capture = False
                    if is_primary:
                        print(
                            f"[Graph] Captured OK | VRAM alloc={torch.cuda.max_memory_allocated()/1e9:.2f}GB "
                            f"resv={torch.cuda.max_memory_reserved()/1e9:.2f}GB",
                            flush=True,
                        )
            else:
                if eager_step_fn is None or graph_mesa_state != mesa_active:
                    eager_accum_fn = (
                        make_step_fn(
                            train_model,
                            raw_model,
                            ema,
                            optimizer,
                            static_x,
                            static_target,
                            args.clip_grad,
                            mesa_active,
                            args.mesa_scale,
                            precision=args.precision,
                            grad_accum=grad_accum,
                            is_final_micro=False,
                            bn_replicas=bn_replicas,
                        )
                        if grad_accum > 1
                        else None
                    )
                    eager_step_fn = make_step_fn(
                        train_model,
                        raw_model,
                        ema,
                        optimizer,
                        static_x,
                        static_target,
                        args.clip_grad,
                        mesa_active,
                        args.mesa_scale,
                        precision=args.precision,
                        grad_accum=grad_accum,
                        is_final_micro=True,
                        bn_replicas=bn_replicas,
                    )
                    graph_mesa_state = mesa_active

            train_model.train()
            ema.module.eval()
            if grad_accum > 1:
                with torch.cuda.stream(compute_stream):
                    optimizer.zero_grad(set_to_none=False)
            loss_accum = torch.zeros((), device=device, dtype=torch.float32)
            compute_stream.wait_stream(torch.cuda.current_stream())
            if aug_stream is not None:
                aug_stream.wait_stream(torch.cuda.current_stream())
            opt_steps = 0
            micro_steps = 0
            train_t0 = time.perf_counter()
            micro_global_bs = local_bs * world_size

            if async_aug:
                copy_done.record(compute_stream)
            batch_iter = _iter_batches(epoch)
            try:
                for micro_idx in range(steps_per_epoch):
                    is_final = (micro_idx + 1) % grad_accum == 0
                    if not async_aug or micro_idx == 0:
                        batch = next(batch_iter, None)
                        if batch is None:
                            raise RuntimeError(f"Missing training micro-batch {micro_idx}/{steps_per_epoch}")
                        if async_aug:
                            _prepare_async(batch)

                    with torch.cuda.stream(compute_stream):
                        if async_aug:
                            compute_stream.wait_event(aug_done)
                            static_x.copy_(staging_x)
                            static_target.copy_(staging_target)
                            copy_done.record(compute_stream)
                        else:
                            batch_imgs, batch_labels, rel_fn = batch
                            if gpu_pil_ra is not None:
                                gpu_pil_ra.apply_inplace(batch_imgs)
                            gpu_aug.augment_into(batch_imgs, batch_labels, static_x, static_target)
                            if rel_fn is not None:
                                rel_fn(cuda_stream=compute_stream)
                        if train_graph is not None:
                            (train_graph if is_final else graph_accum).replay()
                            loss_accum.add_(static_loss if is_final else static_loss_accum)
                        else:
                            loss_accum.add_(eager_step_fn() if is_final else eager_accum_fn())
                    micro_steps += 1
                    if is_final:
                        opt_steps += 1

                    if async_aug and micro_idx + 1 < steps_per_epoch:
                        batch = next(batch_iter, None)
                        if batch is None:
                            raise RuntimeError(f"Missing training micro-batch {micro_idx+1}/{steps_per_epoch}")
                        _prepare_async(batch)

                    if is_final and (
                        opt_steps % args.log_interval == 0 or opt_steps == opt_steps_per_epoch
                    ):
                        torch.cuda.synchronize()
                        avg_t = loss_accum / opt_steps
                        if distributed:
                            dist.all_reduce(avg_t, op=dist.ReduceOp.AVG)
                        avg_loss = avg_t.item()
                        if not math.isfinite(avg_loss):
                            raise RuntimeError(
                                f"NaN/Inf loss detected at epoch {epoch} step {opt_steps}: {avg_loss}"
                            )
                        if is_primary:
                            dt = time.perf_counter() - train_t0
                            ips = (micro_steps * micro_global_bs) / max(dt, 1e-6)
                            print(
                                f"Ep {epoch:3d}/{total_epochs-1} [{opt_steps:4d}/{opt_steps_per_epoch}] "
                                f"loss={avg_loss:.4f} lr={ep_lr:.2e} {ips:8.1f} img/s "
                                f"mesa={int(mesa_active)} vram={torch.cuda.max_memory_allocated()/1e9:.2f}G",
                                flush=True,
                            )
            finally:
                batch_iter.close()

            torch.cuda.synchronize()
            train_dt = time.perf_counter() - train_t0
            train_loss_t = loss_accum / max(opt_steps, 1)
            if distributed:
                dist.all_reduce(train_loss_t, op=dist.ReduceOp.AVG)
            train_loss = train_loss_t.item()
            train_ips = (micro_steps * micro_global_bs) / max(train_dt, 1e-6)

            # Reduce equally sized virtual replicas locally, then across ranks.
            if bn_replicas is not None:
                bn_replicas.reduce_local()
            distribute_bn_reduce(raw_model, distributed)
            distribute_bn_reduce(ema.module, distributed)
            if bn_replicas is not None:
                bn_replicas.reset()

            ema_eval = evaluate_val(
                ema.module, val_loader, device, distributed=distributed, precision=args.precision
            )
            base_top1 = float("nan")
            if (
                epoch == start_epoch
                or (epoch + 1) % args.val_base_interval == 0
                or epoch >= total_epochs - 10
            ):
                base_eval = evaluate_val(
                    raw_model, val_loader, device, distributed=distributed, precision=args.precision
                )
                base_top1 = base_eval["top1"]
            torch.cuda.empty_cache()

            ep_dt = time.perf_counter() - epoch_t0
            elapsed_h = (time.perf_counter() - train_start_wall) / 3600.0
            rem_epochs = total_epochs - (epoch + 1)
            eta_h = (ep_dt * rem_epochs) / 3600.0
            vram_gb = torch.cuda.max_memory_allocated() / 1e9

            is_best = ema_eval["top1"] > best_top1
            if is_best:
                best_top1 = ema_eval["top1"]

            if is_primary:
                print(
                    f"==> Ep {epoch:3d} DONE ({ep_dt:5.1f}s | {train_ips:8.1f} img/s) | "
                    f"train_loss={train_loss:.4f} | EMA top1={ema_eval['top1']:.3f}% top5={ema_eval['top5']:.3f}% "
                    f"(best={best_top1:.3f}%, n={ema_eval['total']}) | base_top1={base_top1:.3f}% | "
                    f"elapsed={elapsed_h:.2f}h ETA={eta_h:.2f}h",
                    flush=True,
                )

                with open(summary_path, "a", newline="") as f:
                    csv.writer(f).writerow(
                        [
                            epoch,
                            f"{ep_lr:.8e}",
                            f"{train_loss:.5f}",
                            f"{train_ips:.1f}",
                            f"{ema_eval['loss']:.5f}",
                            f"{ema_eval['top1']:.4f}",
                            f"{ema_eval['top5']:.4f}",
                            f"{base_top1:.4f}" if not math.isnan(base_top1) else "",
                            f"{ep_dt:.2f}",
                            f"{vram_gb:.2f}",
                        ]
                    )

                save_checkpoint(
                    args.output_dir / "last.pth.tar",
                    raw_model,
                    ema,
                    optimizer,
                    epoch,
                    best_top1,
                    args_dict,
                )
                if is_best:
                    save_checkpoint(
                        args.output_dir / "best.pth.tar",
                        raw_model,
                        ema,
                        optimizer,
                        epoch,
                        best_top1,
                        args_dict,
                    )
                if (epoch + 1) % args.save_interval == 0:
                    save_checkpoint(
                        args.output_dir / f"ckpt_ep{epoch:03d}.pth.tar",
                        raw_model,
                        ema,
                        optimizer,
                        epoch,
                        best_top1,
                        args_dict,
                    )

            if distributed:
                dist.barrier()
    finally:
        # Release CUDA Graph & DALI resources BEFORE destroying NCCL process group (prevents NCCL teardown hang)
        if graph_accum is not None:
            del graph_accum
            graph_accum = None
        if static_loss_accum is not None:
            del static_loss_accum
            static_loss_accum = None
        if train_graph is not None:
            del train_graph
            train_graph = None
        if static_loss is not None:
            del static_loss
            static_loss = None
        if dali_train_loader is not None:
            dali_train_loader.close()
        if dali_gpu_pil_loader is not None:
            dali_gpu_pil_loader.close()
        if hybrid_loader is not None:
            hybrid_loader.close()
        if pil_shm_loader is not None:
            pil_shm_loader.close()
        if legacy_train_loader is not None:
            legacy_train_loader.close()
        val_loader.close()
        gc.collect()
        torch.cuda.synchronize()
        if distributed and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

    if is_primary:
        print(f"*** Training complete! Best EMA Top-1: {best_top1:.3f}% ***", flush=True)


if __name__ == "__main__":
    main()
