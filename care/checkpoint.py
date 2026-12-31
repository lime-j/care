"""Load raw state dicts, timm checkpoints or merged CaReNet weights."""

from pathlib import Path

import torch

from .layers import CaReConv2d, merge
from .model import CaReNet


def load_model(path, variant, num_classes=1000, *, ema=True, cached=None):
    """Load local PyTorch or safetensors weights and return a model in eval mode."""
    if isinstance(path, (str, Path)) and Path(path).suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Install safetensors to load this file.") from exc
        checkpoint = load_file(str(path), device="cpu")
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    native = "model" in checkpoint and "train_cfg" in checkpoint
    if cached is None:
        cached = native
    state = checkpoint["model"] if native else checkpoint.get("state_dict", checkpoint)
    ema_key = "model_ema" if native else "state_dict_ema"
    if ema and checkpoint.get(ema_key) is not None:
        state = checkpoint[ema_key]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = CaReNet(variant, num_classes)
    if cached or not any(k.endswith(".p1") for k in state):
        # Require every cached kernel. Never mix cached and recomputed weights.
        for name, layer in model.named_modules():
            if isinstance(layer, CaReConv2d):
                for key in ("p1", "p2", "p3"):
                    state.pop(f"{name}.{key}", None)
        model = merge(model)
    model.load_state_dict(state)
    return model.eval()


def load_pretrained(variant="m1", *, revision=None, cache_dir=None):
    """Download the merged ImageNet-1K classifier from Hugging Face Hub."""
    variant = variant.removeprefix("carenet_")
    if variant != "m1":
        raise ValueError("Pretrained weights are currently available only for M1.")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("Install the 'hub' extra to download CaReNet weights.") from exc
    path = hf_hub_download(
        repo_id="lime-j/carenet",
        filename=f"carenet-{variant}/model.safetensors",
        revision=revision,
        cache_dir=cache_dir,
    )
    return load_model(path, variant)
