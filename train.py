"""ImageFolder reference training on CPU or CUDA with optional torchrun DDP."""

import argparse
import math
import os
from copy import deepcopy
from pathlib import Path

import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets
from torchvision import transforms as T

from care import CaReNet
from care.model import CONFIGS


def learning_rate(epoch, epochs, warmup, cooldown, peak, minimum):
    if epoch < warmup:
        return peak * (epoch + 1) / warmup
    progress = min(1.0, (epoch - warmup) / max(1, epochs - warmup - cooldown - 1))
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_dir", type=Path)
    parser.add_argument("--model", choices=CONFIGS, default="m1")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=512, help="per process")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--cooldown", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--min-lr", type=float, default=0.00002)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=Path("last.pt"))
    args = parser.parse_args()
    if args.epochs <= args.warmup + args.cooldown:
        parser.error("epochs must exceed warmup + cooldown")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("choose a new output path")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        device = "cuda"
    if world > 1:
        dist.init_process_group("nccl" if device == "cuda" else "gloo")

    dataset = datasets.ImageFolder(
        args.train_dir,
        T.Compose(
            [
                T.RandomResizedCrop(
                    args.size, interpolation=T.InterpolationMode.BICUBIC
                ),
                T.RandomHorizontalFlip(),
                T.RandAugment(),
                T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ]
        ),
    )
    sampler = DistributedSampler(dataset, world, rank)
    loader = DataLoader(
        dataset,
        args.batch_size,
        sampler=sampler,
        drop_last=True,
        num_workers=args.workers,
    )
    if not len(loader):
        parser.error("reduce batch size to fit the training set")
    net = CaReNet(args.model, len(dataset.classes)).to(device)
    model = nn.parallel.DistributedDataParallel(net) if world > 1 else net
    if rank == 0:
        ema = deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        lr = learning_rate(
            epoch, args.epochs, args.warmup, args.cooldown, args.lr, args.min_lr
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        total = torch.zeros((), device=device)
        for images, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(
                model(images.to(device)), labels.to(device)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.02, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            if rank == 0:
                with torch.no_grad():
                    for target, source in zip(
                        ema.state_dict().values(), net.state_dict().values()
                    ):
                        if target.is_floating_point():
                            target.lerp_(source, 0.0005)
                        else:
                            target.copy_(source)
        if world > 1:
            dist.all_reduce(total)
        if rank == 0:
            print(
                f"Epoch {epoch + 1}  lr {lr:.6g}  loss {total.item() / (world * len(loader)):.4f}",
                flush=True,
            )
            temp = args.output.with_suffix(".tmp.pt")
            torch.save(
                {
                    "state_dict": net.state_dict(),
                    "state_dict_ema": ema.state_dict(),
                    "variant": args.model,
                    "classes": dataset.classes,
                    "epoch": epoch + 1,
                },
                temp,
            )
            temp.replace(args.output)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
