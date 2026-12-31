"""Drop-in high-performance CaReNet modules and in-place model optimizer.

Preserves 100% identical state_dict keys, parameter shapes, EMA buffers, and
merge() compatibility for both `care.CaReNet` and `training/timm/models/carenet.py`.
"""

from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from .care_weight import care_weight_fused
from .channel_layernorm import channel_layernorm_fused
from .depthwise_conv import depthwise_conv3x3_nhwc_fused
from .fused_bn_relu import fused_bn2d_relu
from .gated_residual import gated_residual_fused
from .simple_attention import simple_attention_fused


def _as_pair(v):
    return (v, v) if isinstance(v, int) else tuple(v)


def _fast_careconv2d_forward(self, x: torch.Tensor) -> torch.Tensor:
    has_buf = "weight" in self._buffers and self._buffers["weight"] is not None
    if self.training or not has_buf:
        w = care_weight_fused(
            self.p1,
            self.p2,
            self.p3,
            weight_buf=self._buffers["weight"] if (self.training and has_buf) else None,
            out_dtype=x.dtype,
        )
    else:
        w = self._buffers["weight"].to(dtype=x.dtype)

    bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
    stride = _as_pair(self.stride)
    padding = _as_pair(self.padding)
    dilation = _as_pair(self.dilation)
    kh, kw = w.shape[2], w.shape[3]

    # Fast cuBLAS GEMM path for 1x1 convolutions on channels-last NHWC tensors
    if (
        getattr(self, "_use_gemm_1x1", True)
        and kh == 1
        and kw == 1
        and stride == (1, 1)
        and padding == (0, 0)
        and dilation == (1, 1)
        and self.groups == 1
        and x.is_cuda
        and x.is_contiguous(memory_format=torch.channels_last)
    ):
        B, C_in, H, W = x.shape
        C_out = w.shape[0]
        x_2d = x.permute(0, 2, 3, 1).reshape(B * H * W, C_in)
        y_2d = F.linear(x_2d, w.view(C_out, C_in), bias)
        return y_2d.view(B, H, W, C_out).permute(0, 3, 1, 2)

    # Optional fused Triton NHWC 3x3 depthwise path
    if (
        getattr(self, "_use_triton_dwconv", False)
        and kh == 3
        and kw == 3
        and stride == (1, 1)
        and padding == (1, 1)
        and dilation == (1, 1)
        and self.groups == x.shape[1]
        and w.shape[1] == 1
        and x.is_cuda
        and x.is_contiguous(memory_format=torch.channels_last)
    ):
        return depthwise_conv3x3_nhwc_fused(x, w, bias)

    return F.conv2d(x, w, bias, stride, padding, dilation, self.groups)


def _fast_convlayer2d_forward(self, x: torch.Tensor) -> torch.Tensor:
    bn = self.norm
    # Eval-mode on-the-fly Conv+BN weight folding (off by default; Triton fused BN+ReLU is faster on sm_80)
    if (
        getattr(self, "_fold_eval_bn", False)
        and not self.training
        and isinstance(bn, nn.BatchNorm2d)
        and not bn.training
        and x.is_cuda
        and x.is_contiguous(memory_format=torch.channels_last)
        and "weight" in self.conv._buffers
        and self.conv._buffers["weight"] is not None
    ):
        w_raw = self.conv._buffers["weight"]
        invstd = torch.rsqrt(bn.running_var.float() + bn.eps)
        scale = bn.weight.float() * invstd if bn.weight is not None else invstd
        w_eff = (w_raw.float() * scale.view(-1, 1, 1, 1)).to(dtype=x.dtype)
        b_conv = self.conv.bias.float() if self.conv.bias is not None else 0.0
        b_bn = bn.bias.float() if bn.bias is not None else 0.0
        b_eff = (b_bn + (b_conv - bn.running_mean.float()) * scale).to(dtype=x.dtype)

        stride = _as_pair(self.conv.stride)
        padding = _as_pair(self.conv.padding)
        dilation = _as_pair(self.conv.dilation)
        kh, kw = w_eff.shape[2], w_eff.shape[3]
        if (
            getattr(self.conv, "_use_gemm_1x1", True)
            and kh == 1
            and kw == 1
            and stride == (1, 1)
            and padding == (0, 0)
            and dilation == (1, 1)
            and self.conv.groups == 1
        ):
            B, C_in, H, W = x.shape
            C_out = w_eff.shape[0]
            y_2d = F.linear(x.permute(0, 2, 3, 1).reshape(B * H * W, C_in), w_eff.view(C_out, C_in), b_eff)
            if isinstance(self.act, nn.ReLU):
                y_2d = F.relu_(y_2d) if not torch.is_grad_enabled() else F.relu(y_2d)
            elif self.act is not None:
                y_2d = self.act(y_2d)
            return y_2d.view(B, H, W, C_out).permute(0, 3, 1, 2)

        y = F.conv2d(x, w_eff, b_eff, stride, padding, dilation, self.conv.groups)
        if isinstance(self.act, nn.ReLU):
            return F.relu_(y) if not torch.is_grad_enabled() else F.relu(y)
        if self.act is not None:
            return self.act(y)
        return y

    x = self.conv(x)
    if (
        getattr(self, "_use_fused_bn_relu", True)
        and isinstance(bn, nn.BatchNorm2d)
        and (self.act is None or isinstance(self.act, nn.ReLU))
        and x.is_cuda
        and x.is_contiguous(memory_format=torch.channels_last)
    ):
        return fused_bn2d_relu(
            x,
            bn.weight,
            bn.bias,
            bn.running_mean,
            bn.running_var,
            bn.num_batches_tracked,
            bn.training or not bn.track_running_stats,
            momentum=bn.momentum,
            eps=bn.eps,
            apply_relu=(self.act is not None),
            bn_group_size=getattr(self, "_bn_group_size", 0),
        )
    if bn is not None:
        x = bn(x)
    if self.act is not None:
        x = self.act(x)
    return x


def _fast_layernorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    return channel_layernorm_fused(x, self.weight, self.bias, self.eps)


def _fast_simple_attention_forward(self, x: torch.Tensor):
    """Supports both 4D NHWC/NCHW (B, C, H, W) and 3D (B, C, L) inputs seamlessly."""
    if x.ndim == 4:
        B, C, H, W = x.shape
        L = H * W
        is_nhwc = x.is_cuda and x.is_contiguous(memory_format=torch.channels_last)
    else:
        B, C, L = x.shape
        H = int(math.isqrt(L))
        W = H
        is_nhwc = x.is_cuda and x.stride(1) == 1 and x.permute(0, 2, 1).is_contiguous()

    if is_nhwc and self.kq_proj.norm is None and self.kq_proj.act is None:
        # Stay 100% in contiguous (B, L, C) / NHWC with zero layout copies!
        x_blc = (
            x.permute(0, 2, 3, 1).reshape(B, L, C)
            if x.ndim == 4
            else x.permute(0, 2, 1)
        )
        w_kq = self.kq_proj.conv.weight.squeeze(-1).to(dtype=x_blc.dtype)
        b_kq = self.kq_proj.conv.bias
        if b_kq is not None:
            b_kq = b_kq.to(dtype=x_blc.dtype)
        kq_blc = F.linear(x_blc, w_kq, b_kq)  # [B, L, 2*S]

        # Zero-copy view to NHWC [B, 2*S, H, W] for depthwise 3x3 CaReConv2d
        kq_nhwc = kq_blc.view(B, H, W, 2 * self.state_dim).permute(0, 3, 1, 2)
        kq_nhwc = self.dw(kq_nhwc)
        kq_blc = kq_nhwc.permute(0, 2, 3, 1).reshape(B, L, 2 * self.state_dim)

        w_hz = self.hz_proj.conv.weight.squeeze(-1).to(dtype=x_blc.dtype)
        b_hz = self.hz_proj.conv.bias
        if b_hz is not None:
            b_hz = b_hz.to(dtype=x_blc.dtype)
        hz_blc = F.linear(x_blc, w_hz, b_hz)  # [B, L, 2*D]

        y_blc, global_state = simple_attention_fused(kq_blc, hz_blc)

        w_out = self.out_proj.conv.weight.squeeze(-1).to(dtype=y_blc.dtype)
        b_out = self.out_proj.conv.bias
        if b_out is not None:
            b_out = b_out.to(dtype=y_blc.dtype)
        y_blc = F.linear(y_blc, w_out, b_out)
        y_nhwc = y_blc.view(B, H, W, self.d_model).permute(0, 3, 1, 2)
        return y_nhwc, global_state

    # NCHW / CPU fallback using fused attention core when on CUDA
    x_ncl = x.flatten(2) if x.ndim == 4 else x
    kq = self.kq_proj(x_ncl)
    kq = self.dw(kq.view(B, -1, H, W)).flatten(2)
    hz = self.hz_proj(x_ncl)
    if x.is_cuda and x.dtype != torch.float64:
        y_blc, global_state = simple_attention_fused(
            kq.transpose(1, 2).contiguous(), hz.transpose(1, 2).contiguous()
        )
        y = self.out_proj(y_blc.transpose(1, 2).contiguous())
        return y.view(B, -1, H, W).contiguous(), global_state

    k, q = torch.split(kq, [self.state_dim, self.state_dim], dim=1)
    k = self.act(k)
    q = self.act(q)
    h_v, z = torch.split(hz, [self.d_inner, self.d_inner], dim=1)
    global_state = torch.matmul(h_v, k.transpose(-1, -2))
    attn_out = torch.matmul(global_state, q) * (self.state_dim**-0.5)
    y = attn_out * self.act(z)
    y = self.out_proj(y)
    return y.view(B, -1, H, W).contiguous(), global_state


def _fast_careblock_forward(self, x: torch.Tensor):
    x = gated_residual_fused(x, self.dwconv1(x), self.alpha[0])

    x_prev = x
    # Keep 4D NHWC tensor directly through LayerNorm + SimpleAttention (zero flatten copy!)
    x_norm = channel_layernorm_fused(x, self.norm.weight, self.norm.bias, self.norm.eps)
    x_mix, h = self.mixer(x_norm)
    x = gated_residual_fused(x_prev, x_mix, self.alpha[1])

    x = gated_residual_fused(x, self.dwconv2(x), self.alpha[2])
    x = gated_residual_fused(x, self.ffn(x), self.alpha[3])
    return x, h


def _fast_carenet_timm_forward(self, x: torch.Tensor):
    x = self.patch_embed(x)
    stage_weights = (0.2, 0.4, 0.6)

    if getattr(self, "distillation", False):
        weights_dist = self.weights_dist.softmax(-1)
        z = None
        z_dist = None
        for i, (stage, w) in enumerate(zip(self.stages, stage_weights)):
            x, _x_out, h = stage(x)
            h_n = self.norm[i](h).mean(-1)
            logits_i = w * self.heads[i](h_n).float()
            logits_di = weights_dist[i] * self.heads_dist[i](h_n).float()
            z = logits_i if z is None else z + logits_i
            z_dist = logits_di if z_dist is None else z_dist + logits_di
        x_n = self.norm[3](x).mean((2, 3))
        z = z + 0.8 * self.heads[3](x_n).float()
        z_dist = z_dist + weights_dist[3] * self.heads_dist[3](x_n).float()
        if not self.training:
            return (z + z_dist) * 0.5
        return z, z_dist

    z = None
    for i, (stage, w) in enumerate(zip(self.stages, stage_weights)):
        x, _x_out, h = stage(x)
        h_n = self.norm[i](h).mean(-1)
        logits_i = w * self.heads[i](h_n).float()
        z = logits_i if z is None else z + logits_i
    x_n = self.norm[3](x).mean((2, 3))
    return z + 0.8 * self.heads[3](x_n).float()


def _fast_carenet_pkg_forward(self, x: torch.Tensor):
    x = self.patch_embed(x)
    logits = x.new_zeros((x.size(0), self.num_classes), dtype=torch.float32)
    for i, (stage, w) in enumerate(zip(self.stages, (0.2, 0.4, 0.6))):
        x, h = stage(x)
        logits = logits + w * self.heads[i](self.norm[i](h).mean(-1))
    return logits + 0.8 * self.heads[3](self.norm[3](x).mean((2, 3)))


def optimize_carenet(
    model: nn.Module,
    *,
    use_gemm_1x1: bool = True,
    use_fused_bn_relu: bool = True,
    use_triton_dwconv: bool = False,
    bn_group_size: int = 0,
    fold_eval_bn: bool = False,
) -> nn.Module:
    """Patch a CaReNet model in-place to use the fused Triton/CUDA operator suite.

    Works identically on both `care.CaReNet` and `training/timm/models/carenet.py`
    without changing any parameter names, buffer names, or checkpoint layout.
    """
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "CaReConv2d":
            mod._use_gemm_1x1 = use_gemm_1x1
            mod._use_triton_dwconv = use_triton_dwconv
            mod.forward = types.MethodType(_fast_careconv2d_forward, mod)
        elif cls_name == "ConvLayer2D":
            mod._use_fused_bn_relu = use_fused_bn_relu
            mod._bn_group_size = bn_group_size
            mod._fold_eval_bn = fold_eval_bn
            mod.forward = types.MethodType(_fast_convlayer2d_forward, mod)
        elif cls_name in ("LayerNorm1D", "LayerNorm2D"):
            mod.forward = types.MethodType(_fast_layernorm_forward, mod)
        elif cls_name == "SimpleAttention":
            mod.forward = types.MethodType(_fast_simple_attention_forward, mod)
        elif cls_name == "CaReBlock":
            mod.forward = types.MethodType(_fast_careblock_forward, mod)
        elif cls_name == "CaReNet":
            if hasattr(mod, "distillation"):
                mod.forward = types.MethodType(_fast_carenet_timm_forward, mod)
            else:
                mod.forward = types.MethodType(_fast_carenet_pkg_forward, mod)
    return model
