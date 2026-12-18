"""Validate or export a CaReNet classifier."""

import argparse
from pathlib import Path

import torch

from care import merge
from care.checkpoint import load_model
from care.model import CONFIGS


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--model",
        choices=[f"carenet_{variant}" for variant in CONFIGS],
        type=lambda name: f"carenet_{name}" if name in CONFIGS else name,
        required=True,
    )
    parser.add_argument("--val", type=Path)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--classes", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--crop-pct", type=float, default=0.9)
    parser.add_argument(
        "--cached",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use legacy cached convolution weights",
    )
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()
    if not (args.val or args.export):
        parser.error("supply --val or --export")
    model = merge(
        load_model(
            args.checkpoint,
            args.model,
            args.classes,
            ema=not args.no_ema,
            cached=args.cached,
        )
    )
    if args.export:
        with args.export.open("xb") as f:
            torch.save(model.state_dict(), f)
    if args.val:
        from torchvision import datasets
        from torchvision import transforms as T

        data = datasets.ImageFolder(
            args.val,
            T.Compose(
                [
                    T.Resize(
                        int(args.size / args.crop_pct),
                        interpolation=T.InterpolationMode.BICUBIC,
                    ),
                    T.CenterCrop(args.size),
                    T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                ]
            ),
        )
        if len(data.classes) != args.classes:
            parser.error("validation class count differs from --classes")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        correct = 0
        for images, labels in torch.utils.data.DataLoader(
            data, args.batch_size, num_workers=args.workers
        ):
            correct += (model(images.to(device)).argmax(1).cpu() == labels).sum().item()
        print(f"Top-1 {100 * correct / len(data):.3f}% on {len(data)} images")


if __name__ == "__main__":
    main()
