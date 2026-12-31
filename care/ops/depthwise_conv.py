"""Fused Triton NHWC Depthwise 3x3 Convolution (stride=1, padding=1) for CaReNet.

CaReNet M1-M4 executes 18-27 depthwise 3x3 (stride=1, padding=1) convolutions per
forward pass on compact spatial grids (14x14, 7x7, 4x4, 16x16, 8x8). Each Triton
program holds all 9 channel-tile weights in registers and traverses the spatial
plane in coalesced NHWC order, eliminating cuDNN small-spatial launch overhead.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _dwconv3x3_nhwc_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        B,
        H,
        W,
        C,
        HAS_BIAS: tl.constexpr,
        FLIP_WEIGHT: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        c_pid = tl.program_id(1)
        c_offs = c_pid * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        # Weight shape is [C, 1, 3, 3] contiguous => stride(0) = 9
        if FLIP_WEIGHT:
            w00 = tl.load(w_ptr + c_offs * 9 + 8, mask=c_mask, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + c_offs * 9 + 7, mask=c_mask, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + c_offs * 9 + 6, mask=c_mask, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + c_offs * 9 + 5, mask=c_mask, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + c_offs * 9 + 4, mask=c_mask, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + c_offs * 9 + 3, mask=c_mask, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + c_offs * 9 + 2, mask=c_mask, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + c_offs * 9 + 1, mask=c_mask, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + c_offs * 9 + 0, mask=c_mask, other=0.0).to(tl.float32)
        else:
            w00 = tl.load(w_ptr + c_offs * 9 + 0, mask=c_mask, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + c_offs * 9 + 1, mask=c_mask, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + c_offs * 9 + 2, mask=c_mask, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + c_offs * 9 + 3, mask=c_mask, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + c_offs * 9 + 4, mask=c_mask, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + c_offs * 9 + 5, mask=c_mask, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + c_offs * 9 + 6, mask=c_mask, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + c_offs * 9 + 7, mask=c_mask, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + c_offs * 9 + 8, mask=c_mask, other=0.0).to(tl.float32)

        if HAS_BIAS:
            bias = tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        else:
            bias = tl.zeros([BLOCK_C], dtype=tl.float32)

        b_off = b.to(tl.int64) * H * W * C
        base_x = x_ptr + b_off + c_offs
        base_y = y_ptr + b_off + c_offs

        for h in range(0, H):
            hm1 = h - 1
            hp1 = h + 1
            has_top = hm1 >= 0
            has_bot = hp1 < H

            for w in range(0, W):
                wm1 = w - 1
                wp1 = w + 1
                has_left = wm1 >= 0
                has_right = wp1 < W

                acc = bias

                # Center row (h)
                acc += tl.load(base_x + (h * W + w) * C, mask=c_mask, other=0.0).to(tl.float32) * w11
                if has_left:
                    acc += tl.load(base_x + (h * W + wm1) * C, mask=c_mask, other=0.0).to(tl.float32) * w10
                if has_right:
                    acc += tl.load(base_x + (h * W + wp1) * C, mask=c_mask, other=0.0).to(tl.float32) * w12

                # Top row (h - 1)
                if has_top:
                    acc += tl.load(base_x + (hm1 * W + w) * C, mask=c_mask, other=0.0).to(tl.float32) * w01
                    if has_left:
                        acc += tl.load(base_x + (hm1 * W + wm1) * C, mask=c_mask, other=0.0).to(tl.float32) * w00
                    if has_right:
                        acc += tl.load(base_x + (hm1 * W + wp1) * C, mask=c_mask, other=0.0).to(tl.float32) * w02

                # Bottom row (h + 1)
                if has_bot:
                    acc += tl.load(base_x + (hp1 * W + w) * C, mask=c_mask, other=0.0).to(tl.float32) * w21
                    if has_left:
                        acc += tl.load(base_x + (hp1 * W + wm1) * C, mask=c_mask, other=0.0).to(tl.float32) * w20
                    if has_right:
                        acc += tl.load(base_x + (hp1 * W + wp1) * C, mask=c_mask, other=0.0).to(tl.float32) * w22

                tl.store(base_y + (h * W + w) * C, acc, mask=c_mask)

    @triton.jit
    def _dwconv3x3_nhwc_bwd_dw_part_kernel(
        x_ptr,
        dy_ptr,
        dw_part_ptr,
        db_part_ptr,
        B,
        H,
        W,
        C,
        BATCH_PER_CTA: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        c_pid = tl.program_id(1)
        c_offs = c_pid * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        dw00 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw01 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw02 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw10 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw11 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw12 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw20 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw21 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw22 = tl.zeros([BLOCK_C], dtype=tl.float32)
        db = tl.zeros([BLOCK_C], dtype=tl.float32)

        b_start = pid_b * BATCH_PER_CTA
        b_end = tl.minimum(b_start + BATCH_PER_CTA, B)

        for b in range(b_start, b_end):
            b_off = b.to(tl.int64) * H * W * C
            bx = x_ptr + b_off + c_offs
            bdy = dy_ptr + b_off + c_offs
            for h in range(0, H):
                hm1 = h - 1
                hp1 = h + 1
                has_top = hm1 >= 0
                has_bot = hp1 < H
                for w in range(0, W):
                    wm1 = w - 1
                    wp1 = w + 1
                    has_left = wm1 >= 0
                    has_right = wp1 < W

                    dy = tl.load(bdy + (h * W + w) * C, mask=c_mask, other=0.0).to(tl.float32)
                    if HAS_BIAS:
                        db += dy

                    dw11 += dy * tl.load(bx + (h * W + w) * C, mask=c_mask, other=0.0).to(tl.float32)
                    if has_left:
                        dw10 += dy * tl.load(bx + (h * W + wm1) * C, mask=c_mask, other=0.0).to(tl.float32)
                    if has_right:
                        dw12 += dy * tl.load(bx + (h * W + wp1) * C, mask=c_mask, other=0.0).to(tl.float32)
                    if has_top:
                        dw01 += dy * tl.load(bx + (hm1 * W + w) * C, mask=c_mask, other=0.0).to(tl.float32)
                        if has_left:
                            dw00 += dy * tl.load(bx + (hm1 * W + wm1) * C, mask=c_mask, other=0.0).to(tl.float32)
                        if has_right:
                            dw02 += dy * tl.load(bx + (hm1 * W + wp1) * C, mask=c_mask, other=0.0).to(tl.float32)
                    if has_bot:
                        dw21 += dy * tl.load(bx + (hp1 * W + w) * C, mask=c_mask, other=0.0).to(tl.float32)
                        if has_left:
                            dw20 += dy * tl.load(bx + (hp1 * W + wm1) * C, mask=c_mask, other=0.0).to(tl.float32)
                        if has_right:
                            dw22 += dy * tl.load(bx + (hp1 * W + wp1) * C, mask=c_mask, other=0.0).to(tl.float32)

        base_out = dw_part_ptr + pid_b * C * 9 + c_offs * 9
        tl.store(base_out + 0, dw00, mask=c_mask)
        tl.store(base_out + 1, dw01, mask=c_mask)
        tl.store(base_out + 2, dw02, mask=c_mask)
        tl.store(base_out + 3, dw10, mask=c_mask)
        tl.store(base_out + 4, dw11, mask=c_mask)
        tl.store(base_out + 5, dw12, mask=c_mask)
        tl.store(base_out + 6, dw20, mask=c_mask)
        tl.store(base_out + 7, dw21, mask=c_mask)
        tl.store(base_out + 8, dw22, mask=c_mask)
        if HAS_BIAS:
            tl.store(db_part_ptr + pid_b * C + c_offs, db, mask=c_mask)

    @triton.jit
    def _dwconv3x3_reduce_kernel(
        part_ptr,
        out_ptr,
        num_parts,
        n_elem,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for p in range(0, num_parts):
            acc += tl.load(part_ptr + p * n_elem + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, acc, mask=mask)


@torch.library.custom_op("care_ops::dwconv3x3_nhwc_fwd", mutates_args=())
def _dwconv3x3_nhwc_fwd_op(
    x_bhwc: torch.Tensor,
    w_c133: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    B, H, W, C = x_bhwc.shape
    x_c = x_bhwc.contiguous()
    w_c = w_c133.contiguous()
    y = torch.empty_like(x_c)
    has_bias = bias is not None
    b_c = bias.contiguous() if has_bias else x_c
    block_c = 32 if C <= 32 else (64 if C <= 64 else 128)
    grid = (B, triton.cdiv(C, block_c))
    _dwconv3x3_nhwc_fwd_kernel[grid](
        x_c, w_c, b_c, y, B, H, W, C,
        HAS_BIAS=has_bias, FLIP_WEIGHT=False, BLOCK_C=block_c, num_warps=4,
    )
    return y


@_dwconv3x3_nhwc_fwd_op.register_fake
def _dwconv3x3_nhwc_fwd_fake(
    x_bhwc: torch.Tensor,
    w_c133: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty_like(x_bhwc)


@torch.library.custom_op("care_ops::dwconv3x3_nhwc_bwd", mutates_args=())
def _dwconv3x3_nhwc_bwd_op(
    dy_bhwc: torch.Tensor,
    x_bhwc: torch.Tensor,
    w_c133: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, W, C = x_bhwc.shape
    dy_c = dy_bhwc.contiguous()
    x_c = x_bhwc.contiguous()
    w_c = w_c133.contiguous()
    block_c = 32 if C <= 32 else (64 if C <= 64 else 128)
    c_tiles = triton.cdiv(C, block_c)

    # dx via flipped 3x3 depthwise conv
    dx = torch.empty_like(x_c)
    _dwconv3x3_nhwc_fwd_kernel[(B, c_tiles)](
        dy_c, w_c, dx, dx, B, H, W, C,
        HAS_BIAS=False, FLIP_WEIGHT=True, BLOCK_C=block_c, num_warps=4,
    )

    # dw (+ db) via split-B reduction
    batch_per_cta = max(1, B // 64)
    for bucket in (1, 2, 4, 8, 16, 32):
        if batch_per_cta <= bucket:
            batch_per_cta = bucket
            break
    num_parts = triton.cdiv(B, batch_per_cta)
    dw_part = torch.empty((num_parts, C * 9), device=x_c.device, dtype=torch.float32)
    db_part = (
        torch.empty((num_parts, C), device=x_c.device, dtype=torch.float32)
        if has_bias
        else dw_part
    )
    _dwconv3x3_nhwc_bwd_dw_part_kernel[(num_parts, c_tiles)](
        x_c, dy_c, dw_part, db_part, B, H, W, C,
        BATCH_PER_CTA=batch_per_cta, HAS_BIAS=has_bias, BLOCK_C=block_c, num_warps=4,
    )

    dw = torch.empty((C, 1, 3, 3), device=x_c.device, dtype=w_c.dtype)
    _dwconv3x3_reduce_kernel[(triton.cdiv(C * 9, 256),)](
        dw_part, dw, num_parts, C * 9, BLOCK=256
    )
    if has_bias:
        db = torch.empty((C,), device=x_c.device, dtype=w_c.dtype)
        _dwconv3x3_reduce_kernel[(triton.cdiv(C, 128),)](
            db_part, db, num_parts, C, BLOCK=128
        )
    else:
        db = torch.empty((0,), device=x_c.device, dtype=w_c.dtype)
    return dx, dw, db


@_dwconv3x3_nhwc_bwd_op.register_fake
def _dwconv3x3_nhwc_bwd_fake(
    dy_bhwc: torch.Tensor,
    x_bhwc: torch.Tensor,
    w_c133: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C = x_bhwc.shape[-1]
    return (
        torch.empty_like(x_bhwc),
        torch.empty_like(w_c133),
        torch.empty((C,), device=x_bhwc.device, dtype=w_c133.dtype)
        if has_bias
        else torch.empty((0,), device=x_bhwc.device, dtype=w_c133.dtype),
    )


def _dw_setup(ctx, inputs, output):
    x_bhwc, w_c133, bias = inputs
    ctx.has_bias = bias is not None
    ctx.save_for_backward(x_bhwc, w_c133)


def _dw_bwd(ctx, grad_out):
    x_bhwc, w_c133 = ctx.saved_tensors
    dx, dw, db = _dwconv3x3_nhwc_bwd_op(grad_out, x_bhwc, w_c133, ctx.has_bias)
    return dx, dw, (db if ctx.has_bias else None)


_dwconv3x3_nhwc_fwd_op.register_autograd(_dw_bwd, setup_context=_dw_setup)


def depthwise_conv3x3_nhwc_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused NHWC 3x3 depthwise conv (stride=1, padding=1) for compact feature maps."""
    if not (
        HAS_TRITON
        and x.is_cuda
        and x.ndim == 4
        and x.dtype != torch.float64
        and x.is_contiguous(memory_format=torch.channels_last)
        and weight.shape[1] == 1
        and weight.shape[2] == 3
        and weight.shape[3] == 3
        and x.shape[2] <= 28
        and x.shape[3] <= 28
    ):
        return F.conv2d(x, weight, bias, stride=1, padding=1, groups=x.shape[1])

    B, C, H, W = x.shape
    x_bhwc = x.permute(0, 2, 3, 1)
    y_bhwc = _dwconv3x3_nhwc_fwd_op(x_bhwc, weight, bias)
    return y_bhwc.permute(0, 3, 1, 2)
