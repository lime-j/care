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
    parser.add_argument("--no-tf32", action="store_true", help="use FP32 on CUDA")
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
        if args.export.suffix == ".safetensors":
            from safetensors.torch import save

            state = {k: v.contiguous() for k, v in model.state_dict().items()}
            data = save(state, metadata={"format": "pt"})
            with args.export.open("xb") as f:
                f.write(data)
        else:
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
                    T.PILToTensor(),
                ]
            ),
        )
        if len(data.classes) != args.classes:
            parser.error("validation class count differs from --classes")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if args.no_tf32 and device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        model.to(device=device, memory_format=torch.channels_last)
        mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        inv_std = 1 / torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        correct = correct5 = 0
        for images, labels in torch.utils.data.DataLoader(
            data, args.batch_size, num_workers=args.workers
        ):
            images = images.to(
                device=device, dtype=torch.float32, memory_format=torch.channels_last
            )
            images.mul_(1 / 255).sub_(mean).mul_(inv_std)
            pred = model(images).topk(min(5, args.classes), dim=1).indices.cpu()
            hits = pred.eq(labels[:, None])
            correct += hits[:, 0].sum().item()
            correct5 += hits.sum().item()
        print(f"Top-1 {100 * correct / len(data):.3f}% on {len(data)} images")
        if args.classes >= 5:
            print(f"Top-5 {100 * correct5 / len(data):.3f}% on {len(data)} images")


if __name__ == "__main__":
    main()
