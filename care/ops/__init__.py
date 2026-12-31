"""High-performance Triton/CUDA operator suite for CaReNet."""

from .care_weight import HAS_TRITON, care_weight_fused
from .channel_layernorm import channel_layernorm_fused
from .depthwise_conv import depthwise_conv3x3_nhwc_fused
from .fused_bn_relu import fused_bn2d_relu
from .fused_ema import FastModelEmaV2, FusedRandomErasing
from .gated_residual import gated_residual_fused
from .modules import optimize_carenet
from .simple_attention import simple_attention_fused

__all__ = [
    "HAS_TRITON",
    "FastModelEmaV2",
    "FusedRandomErasing",
    "care_weight_fused",
    "channel_layernorm_fused",
    "depthwise_conv3x3_nhwc_fused",
    "fused_bn2d_relu",
    "gated_residual_fused",
    "optimize_carenet",
    "simple_attention_fused",
]
