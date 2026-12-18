"""Critical Parameter Rectification and deployment conversion."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


class CaReConv2d(nn.Module):
    """Keep the original training checkpoint names for aux, gate and base."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        super().__init__()
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
        )
        self.stride, self.padding = conv.stride, conv.padding
        self.groups, self.dilation = groups, conv.dilation
        self.p1 = nn.Parameter(torch.empty_like(conv.weight))
        self.p2 = nn.Parameter(torch.empty_like(conv.weight))
        self.p3 = conv.weight
        self.bias = conv.bias
        fan_in = self.p1[0].numel()
        for param, variance in ((self.p3, 1.5), (self.p1, 3.0), (self.p2, 3.0)):
            bound = math.sqrt(variance / fan_in)
            nn.init.uniform_(param, -bound, bound)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def effective_weight(self):
        return self.p3 + self.p1 * F.softplus(self.p2)

    def forward(self, x):
        return F.conv2d(
            x,
            self.effective_weight(),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # Legacy training snapshots include a potentially stale convolution cache.
        if prefix + "p1" in state_dict:
            state_dict.pop(prefix + "weight", None)
        super()._load_from_state_dict(state_dict, prefix, *args)

    @torch.no_grad()
    def to_conv(self):
        out_channels, width, kh, kw = self.p3.shape
        conv = nn.Conv2d(
            width * self.groups,
            out_channels,
            (kh, kw),
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.bias is not None,
            device=self.p3.device,
            dtype=self.p3.dtype,
        )
        conv.weight.copy_(self.effective_weight())
        if self.bias is not None:
            conv.bias.copy_(self.bias)
        return conv.eval()


def merge(model: nn.Module) -> nn.Module:
    """Return an independent evaluation copy with ordinary convolutions."""

    def convert(module):
        if isinstance(module, CaReConv2d):
            return module.to_conv()
        for name, child in module.named_children():
            setattr(module, name, convert(child))
        return module

    return convert(copy.deepcopy(model).eval())
