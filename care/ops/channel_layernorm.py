"""Fused Triton Channel LayerNorm for NHWC (2D), NCHW (2D), and NCL (1D) tensors.

Replaces the 8-kernel eager sequence (mean, var, sub, add, sqrt, div, mul, add)
with a single fused forward kernel and deterministic two-stage backward kernel.
Supports both contiguous-channel (NHWC / NLC) and contiguous-spatial (NCHW / NCL)
layouts with exact FP32 accumulation.
"""

from __future__ import annotations

import torch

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
    def _ln_lastdim_fwd_kernel(
        x_ptr,
        y_ptr,
        w_ptr,
        b_ptr,
        mean_ptr,
        rstd_ptr,
        N,
        C,
        eps,
        HAS_AFFINE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        cols = tl.arange(0, BLOCK_C)
        mask = cols < C
        off = row.to(tl.int64) * C + cols

        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / C
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / C
        rstd = tl.rsqrt(var + eps)
        x_hat = diff * rstd

        if HAS_AFFINE:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = x_hat * w + b
        else:
            y = x_hat

        tl.store(y_ptr + off, y, mask=mask)
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)

    @triton.jit
    def _ln_lastdim_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        mean_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        db_part_ptr,
        N,
        C,
        ROWS_PER_CTA: tl.constexpr,
        HAS_AFFINE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_C)
        mask = cols < C
        if HAS_AFFINE:
            w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
            dw_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
            db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)

        row_start = pid * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, N)
        inv_c = 1.0 / C

        for row in range(row_start, row_end):
            off = row.to(tl.int64) * C + cols
            x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
            mean = tl.load(mean_ptr + row)
            rstd = tl.load(rstd_ptr + row)

            x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
            if HAS_AFFINE:
                wdy = tl.where(mask, dy * w, 0.0)
                dw_acc += dy * x_hat
                db_acc += dy
            else:
                wdy = tl.where(mask, dy, 0.0)

            c1 = tl.sum(wdy, axis=0) * inv_c
            c2 = tl.sum(wdy * x_hat, axis=0) * inv_c
            dx = (wdy - c1 - x_hat * c2) * rstd
            tl.store(dx_ptr + off, dx, mask=mask)

        if HAS_AFFINE:
            part_off = pid * C + cols
            tl.store(dw_part_ptr + part_off, dw_acc, mask=mask)
            tl.store(db_part_ptr + part_off, db_acc, mask=mask)

    @triton.jit
    def _ln_reduce_parts_kernel(
        dw_part_ptr,
        db_part_ptr,
        dw_ptr,
        db_ptr,
        num_parts,
        C,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = cols < C
        dw_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        db_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for p in range(0, num_parts):
            off = p * C + cols
            dw_acc += tl.load(dw_part_ptr + off, mask=mask, other=0.0)
            db_acc += tl.load(db_part_ptr + off, mask=mask, other=0.0)
        tl.store(dw_ptr + cols, dw_acc, mask=mask)
        tl.store(db_ptr + cols, db_acc, mask=mask)

    @triton.jit
    def _ln_ncl_fwd_kernel(
        x_ptr,
        y_ptr,
        w_ptr,
        b_ptr,
        mean_ptr,
        rstd_ptr,
        B,
        C,
        L,
        eps,
        HAS_AFFINE: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        b = tl.program_id(0)
        l_pid = tl.program_id(1)
        l_offs = l_pid * BLOCK_L + tl.arange(0, BLOCK_L)
        l_mask = l_offs < L
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        mask = c_mask[:, None] & l_mask[None, :]
        base = b.to(tl.int64) * C * L + c_offs[:, None].to(tl.int64) * L + l_offs[None, :]
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x, axis=0) / C
        diff = tl.where(mask, x - mean[None, :], 0.0)
        var = tl.sum(diff * diff, axis=0) / C
        rstd = tl.rsqrt(var + eps)
        x_hat = diff * rstd[None, :]

        if HAS_AFFINE:
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            b_val = tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            y = x_hat * w[:, None] + b_val[:, None]
        else:
            y = x_hat

        tl.store(y_ptr + base, y, mask=mask)
        tl.store(mean_ptr + b.to(tl.int64) * L + l_offs, mean, mask=l_mask)
        tl.store(rstd_ptr + b.to(tl.int64) * L + l_offs, rstd, mask=l_mask)

    @triton.jit
    def _ln_ncl_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        mean_ptr,
        rstd_ptr,
        dx_ptr,
        dw_part_ptr,
        db_part_ptr,
        B,
        C,
        L,
        HAS_AFFINE: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        b = tl.program_id(0)
        l_pid = tl.program_id(1)
        l_offs = l_pid * BLOCK_L + tl.arange(0, BLOCK_L)
        l_mask = l_offs < L
        c_offs = tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        mask = c_mask[:, None] & l_mask[None, :]

        base = b.to(tl.int64) * C * L + c_offs[:, None].to(tl.int64) * L + l_offs[None, :]
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + base, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + b.to(tl.int64) * L + l_offs, mask=l_mask, other=0.0)
        rstd = tl.load(rstd_ptr + b.to(tl.int64) * L + l_offs, mask=l_mask, other=0.0)

        x_hat = tl.where(mask, (x - mean[None, :]) * rstd[None, :], 0.0)
        if HAS_AFFINE:
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            wdy = tl.where(mask, dy * w[:, None], 0.0)
        else:
            wdy = tl.where(mask, dy, 0.0)

        inv_c = 1.0 / C
        c1 = tl.sum(wdy, axis=0) * inv_c
        c2 = tl.sum(wdy * x_hat, axis=0) * inv_c
        dx = (wdy - c1[None, :] - x_hat * c2[None, :]) * rstd[None, :]
        tl.store(dx_ptr + base, dx, mask=mask)

        if HAS_AFFINE:
            num_l_tiles = tl.cdiv(L, BLOCK_L)
            part_id = b * num_l_tiles + l_pid
            dw_tile = tl.sum(tl.where(mask, dy * x_hat, 0.0), axis=1)
            db_tile = tl.sum(tl.where(mask, dy, 0.0), axis=1)
            tl.store(dw_part_ptr + part_id * C + c_offs, dw_tile, mask=c_mask)
            tl.store(db_part_ptr + part_id * C + c_offs, db_tile, mask=c_mask)


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _ref_channel_ln(x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, keepdim=True, unbiased=False)
    y = (x - mean) / torch.sqrt(var + eps)
    if weight is not None:
        shape = [1, x.shape[1]] + [1] * (x.ndim - 2)
        y = y * weight.view(shape) + bias.view(shape)
    return y


@torch.library.custom_op("care_ops::channel_ln_lastdim_fwd", mutates_args=())
def _channel_ln_lastdim_fwd_op(
    x_2d: torch.Tensor,
    weight_1d: torch.Tensor | None,
    bias_1d: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x_2d.shape
    x_c = x_2d.contiguous()
    y = torch.empty_like(x_c)
    mean = torch.empty((N,), device=x_c.device, dtype=torch.float32)
    rstd = torch.empty((N,), device=x_c.device, dtype=torch.float32)
    has_affine = weight_1d is not None
    w_c = weight_1d.contiguous() if has_affine else x_c
    b_c = bias_1d.contiguous() if has_affine else x_c
    block_c = max(16, _next_pow2(C))
    num_warps = 4 if block_c <= 256 else 8
    _ln_lastdim_fwd_kernel[(N,)](
        x_c, y, w_c, b_c, mean, rstd, N, C, eps,
        HAS_AFFINE=has_affine, BLOCK_C=block_c, num_warps=num_warps,
    )
    return y, mean, rstd


@_channel_ln_lastdim_fwd_op.register_fake
def _channel_ln_lastdim_fwd_fake(
    x_2d: torch.Tensor,
    weight_1d: torch.Tensor | None,
    bias_1d: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = x_2d.shape[0]
    return (
        torch.empty_like(x_2d),
        torch.empty((N,), device=x_2d.device, dtype=torch.float32),
        torch.empty((N,), device=x_2d.device, dtype=torch.float32),
    )


@torch.library.custom_op("care_ops::channel_ln_lastdim_bwd", mutates_args=())
def _channel_ln_lastdim_bwd_op(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight_1d: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x_2d.shape
    dy_c = dy_2d.contiguous()
    x_c = x_2d.contiguous()
    dx = torch.empty_like(x_c)
    has_affine = weight_1d is not None
    block_c = max(16, _next_pow2(C))

    # Choose CTA count to saturate RTX 4090 (128 SMs) while minimizing partial buffer
    target_ctas = 512 if N >= 8192 else max(1, min(256, N))
    rows_per_cta = max(1, (N + target_ctas - 1) // target_ctas)
    # Round rows_per_cta to a nice power-of-2 bucket to limit Triton specialization
    for bucket in (1, 4, 16, 64, 128, 256, 512, 1024):
        if rows_per_cta <= bucket:
            rows_per_cta = bucket
            break
    num_parts = triton.cdiv(N, rows_per_cta)

    if has_affine:
        w_c = weight_1d.contiguous()
        dw_part = torch.empty((num_parts, C), device=x_c.device, dtype=torch.float32)
        db_part = torch.empty((num_parts, C), device=x_c.device, dtype=torch.float32)
    else:
        w_c = x_c
        dw_part = x_c
        db_part = x_c

    num_warps = 4 if block_c <= 256 else 8
    _ln_lastdim_bwd_dx_kernel[(num_parts,)](
        dy_c, x_c, w_c, mean, rstd, dx, dw_part, db_part,
        N, C, ROWS_PER_CTA=rows_per_cta, HAS_AFFINE=has_affine,
        BLOCK_C=block_c, num_warps=num_warps,
    )

    if has_affine:
        dw = torch.empty((C,), device=x_c.device, dtype=weight_1d.dtype)
        db = torch.empty((C,), device=x_c.device, dtype=weight_1d.dtype)
        red_block = min(256, block_c)
        _ln_reduce_parts_kernel[(triton.cdiv(C, red_block),)](
            dw_part, db_part, dw, db, num_parts, C, BLOCK_C=red_block
        )
    else:
        dw = torch.empty((0,), device=x_c.device, dtype=x_c.dtype)
        db = torch.empty((0,), device=x_c.device, dtype=x_c.dtype)
    return dx, dw, db


@_channel_ln_lastdim_bwd_op.register_fake
def _channel_ln_lastdim_bwd_fake(
    dy_2d: torch.Tensor,
    x_2d: torch.Tensor,
    weight_1d: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C = x_2d.shape[1]
    if weight_1d is not None:
        return (
            torch.empty_like(x_2d),
            torch.empty((C,), device=x_2d.device, dtype=weight_1d.dtype),
            torch.empty((C,), device=x_2d.device, dtype=weight_1d.dtype),
        )
    return (
        torch.empty_like(x_2d),
        torch.empty((0,), device=x_2d.device, dtype=x_2d.dtype),
        torch.empty((0,), device=x_2d.device, dtype=x_2d.dtype),
    )


def _lastdim_setup(ctx, inputs, output):
    x_2d, weight_1d, _bias_1d, _eps = inputs
    _y, mean, rstd = output
    ctx.has_affine = weight_1d is not None
    if weight_1d is not None:
        ctx.save_for_backward(x_2d, weight_1d, mean, rstd)
    else:
        ctx.save_for_backward(x_2d, mean, rstd)


def _lastdim_bwd(ctx, grad_y, _grad_mean, _grad_rstd):
    if ctx.has_affine:
        x_2d, weight_1d, mean, rstd = ctx.saved_tensors
        dx, dw, db = _channel_ln_lastdim_bwd_op(grad_y, x_2d, weight_1d, mean, rstd)
        return dx, dw, db, None
    x_2d, mean, rstd = ctx.saved_tensors
    dx, _, _ = _channel_ln_lastdim_bwd_op(grad_y, x_2d, None, mean, rstd)
    return dx, None, None, None


_channel_ln_lastdim_fwd_op.register_autograd(_lastdim_bwd, setup_context=_lastdim_setup)


@torch.library.custom_op("care_ops::channel_ln_ncl_fwd", mutates_args=())
def _channel_ln_ncl_fwd_op(
    x_ncl: torch.Tensor,
    weight_1d: torch.Tensor | None,
    bias_1d: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, L = x_ncl.shape
    x_c = x_ncl.contiguous()
    y = torch.empty_like(x_c)
    mean = torch.empty((B, L), device=x_c.device, dtype=torch.float32)
    rstd = torch.empty((B, L), device=x_c.device, dtype=torch.float32)
    has_affine = weight_1d is not None
    w_c = weight_1d.contiguous() if has_affine else x_c
    b_c = bias_1d.contiguous() if has_affine else x_c
    block_c = max(16, _next_pow2(C))
    block_l = 16 if L <= 16 else (32 if L <= 64 else 64)
    grid = (B, triton.cdiv(L, block_l))
    _ln_ncl_fwd_kernel[grid](
        x_c, y, w_c, b_c, mean, rstd, B, C, L, eps,
        HAS_AFFINE=has_affine, BLOCK_C=block_c, BLOCK_L=block_l,
        num_warps=4 if block_c <= 256 else 8,
    )
    return y, mean, rstd


@_channel_ln_ncl_fwd_op.register_fake
def _channel_ln_ncl_fwd_fake(
    x_ncl: torch.Tensor,
    weight_1d: torch.Tensor | None,
    bias_1d: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, _C, L = x_ncl.shape
    return (
        torch.empty_like(x_ncl),
        torch.empty((B, L), device=x_ncl.device, dtype=torch.float32),
        torch.empty((B, L), device=x_ncl.device, dtype=torch.float32),
    )


@torch.library.custom_op("care_ops::channel_ln_ncl_bwd", mutates_args=())
def _channel_ln_ncl_bwd_op(
    dy_ncl: torch.Tensor,
    x_ncl: torch.Tensor,
    weight_1d: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, L = x_ncl.shape
    dy_c = dy_ncl.contiguous()
    x_c = x_ncl.contiguous()
    dx = torch.empty_like(x_c)
    has_affine = weight_1d is not None
    block_c = max(16, _next_pow2(C))
    block_l = 16 if L <= 16 else (32 if L <= 64 else 64)
    num_l_tiles = triton.cdiv(L, block_l)
    num_parts = B * num_l_tiles

    if has_affine:
        w_c = weight_1d.contiguous()
        dw_part = torch.empty((num_parts, C), device=x_c.device, dtype=torch.float32)
        db_part = torch.empty((num_parts, C), device=x_c.device, dtype=torch.float32)
    else:
        w_c = x_c
        dw_part = x_c
        db_part = x_c

    _ln_ncl_bwd_dx_kernel[(B, num_l_tiles)](
        dy_c, x_c, w_c, mean, rstd, dx, dw_part, db_part,
        B, C, L, HAS_AFFINE=has_affine, BLOCK_C=block_c, BLOCK_L=block_l,
        num_warps=4 if block_c <= 256 else 8,
    )
    if has_affine:
        dw = torch.empty((C,), device=x_c.device, dtype=weight_1d.dtype)
        db = torch.empty((C,), device=x_c.device, dtype=weight_1d.dtype)
        red_block = min(256, block_c)
        _ln_reduce_parts_kernel[(triton.cdiv(C, red_block),)](
            dw_part, db_part, dw, db, num_parts, C, BLOCK_C=red_block
        )
    else:
        dw = torch.empty((0,), device=x_c.device, dtype=x_c.dtype)
        db = torch.empty((0,), device=x_c.device, dtype=x_c.dtype)
    return dx, dw, db


@_channel_ln_ncl_bwd_op.register_fake
def _channel_ln_ncl_bwd_fake(
    dy_ncl: torch.Tensor,
    x_ncl: torch.Tensor,
    weight_1d: torch.Tensor | None,
    mean: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C = x_ncl.shape[1]
    if weight_1d is not None:
        return (
            torch.empty_like(x_ncl),
            torch.empty((C,), device=x_ncl.device, dtype=weight_1d.dtype),
            torch.empty((C,), device=x_ncl.device, dtype=weight_1d.dtype),
        )
    return (
        torch.empty_like(x_ncl),
        torch.empty((0,), device=x_ncl.device, dtype=x_ncl.dtype),
        torch.empty((0,), device=x_ncl.device, dtype=x_ncl.dtype),
    )


def _ncl_setup(ctx, inputs, output):
    x_ncl, weight_1d, _bias_1d, _eps = inputs
    _y, mean, rstd = output
    ctx.has_affine = weight_1d is not None
    if weight_1d is not None:
        ctx.save_for_backward(x_ncl, weight_1d, mean, rstd)
    else:
        ctx.save_for_backward(x_ncl, mean, rstd)


def _ncl_bwd(ctx, grad_y, _grad_mean, _grad_rstd):
    if ctx.has_affine:
        x_ncl, weight_1d, mean, rstd = ctx.saved_tensors
        dx, dw, db = _channel_ln_ncl_bwd_op(grad_y, x_ncl, weight_1d, mean, rstd)
        return dx, dw, db, None
    x_ncl, mean, rstd = ctx.saved_tensors
    dx, _, _ = _channel_ln_ncl_bwd_op(grad_y, x_ncl, None, mean, rstd)
    return dx, None, None, None


_channel_ln_ncl_fwd_op.register_autograd(_ncl_bwd, setup_context=_ncl_setup)


def channel_layernorm_fused(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply channel-wise LayerNorm across dim=1 for (B, C, H, W) or (B, C, L)."""
    C = x.shape[1]
    if not (HAS_TRITON and x.is_cuda and x.dtype != torch.float64 and C <= 1024):
        return _ref_channel_ln(x, weight, bias, eps)

    w_1d = weight.reshape(C) if weight is not None else None
    b_1d = bias.reshape(C) if bias is not None else None

    if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
        B, C, H, W = x.shape
        x_2d = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
        y_2d, _, _ = _channel_ln_lastdim_fwd_op(x_2d, w_1d, b_1d, eps)
        return y_2d.view(B, H, W, C).permute(0, 3, 1, 2)

    if x.ndim == 4:
        B, C, H, W = x.shape
        x_ncl = x.contiguous().view(B, C, H * W)
        y_ncl, _, _ = _channel_ln_ncl_fwd_op(x_ncl, w_1d, b_1d, eps)
        return y_ncl.view(B, C, H, W)

    if x.ndim == 3:
        # Check if channel-last (B, C, L) with stride(1) == 1
        B, C, L = x.shape
        if x.stride(1) == 1 and x.permute(0, 2, 1).is_contiguous():
            x_2d = x.permute(0, 2, 1).reshape(B * L, C)
            y_2d, _, _ = _channel_ln_lastdim_fwd_op(x_2d, w_1d, b_1d, eps)
            return y_2d.view(B, L, C).permute(0, 2, 1)
        y_ncl, _, _ = _channel_ln_ncl_fwd_op(x.contiguous(), w_1d, b_1d, eps)
        return y_ncl

    return _ref_channel_ln(x, weight, bias, eps)
