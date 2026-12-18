"""Load raw state dicts, timm checkpoints or merged CaReNet weights."""

import torch

from .layers import CaReConv2d, merge
from .model import CaReNet


def load_model(path, variant, num_classes=1000, *, ema=True, cached=None):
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
