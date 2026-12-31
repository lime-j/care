"""Fused Triton Sigmoid-Gated Residual Blend for CaReBlock LayerScale.

Computes:
    a = sigmoid(alpha)
    out = (1 - a) * x + a * y = x + a * (y - x)

in a single fused forward pass, and computes (dx, dy, d_alpha) in a single
fused backward pass + deterministic channel reduction.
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
    def _gated_res_nhwc_fwd_kernel(
        x_ptr,
        y_ptr,
        alpha_ptr,
        out_ptr,
        N,
        C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        n_mask = n_offs < N
        c_mask = c_offs < C
        mask = n_mask[:, None] & c_mask[None, :]

        a_raw = tl.load(alpha_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        a = tl.sigmoid(a_raw)

        offs = n_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = x + a[None, :] * (y - x)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _gated_res_nhwc_bwd_kernel(
        dout_ptr,
        x_ptr,
        y_ptr,
        alpha_ptr,
        dx_ptr,
        dy_ptr,
        da_part_ptr,
        N,
        C,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        a_raw = tl.load(alpha_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        a = tl.sigmoid(a_raw)
        one_minus_a = 1.0 - a
        da_acc = tl.zeros([BLOCK_C], dtype=tl.float32)

        row_start = pid_n * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, N)

        for r in range(row_start, row_end, BLOCK_N):
            n_offs = r + tl.arange(0, BLOCK_N)
            n_mask = n_offs < row_end
            mask = n_mask[:, None] & c_mask[None, :]
            offs = n_offs[:, None].to(tl.int64) * C + c_offs[None, :]

            dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            dx = one_minus_a[None, :] * dout
            dy = a[None, :] * dout
            da_acc += tl.sum(tl.where(mask, dout * (y - x), 0.0), axis=0)

            tl.store(dx_ptr + offs, dx, mask=mask)
            tl.store(dy_ptr + offs, dy, mask=mask)

        da_part = da_acc * (a * one_minus_a)
        tl.store(da_part_ptr + pid_n * C + c_offs, da_part, mask=c_mask)

    @triton.jit
    def _reduce_1d_parts_kernel(
        part_ptr,
        out_ptr,
        num_parts,
        C,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        c_offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for p in range(0, num_parts):
            acc += tl.load(part_ptr + p * C + c_offs, mask=c_mask, other=0.0)
        tl.store(out_ptr + c_offs, acc, mask=c_mask)

    @triton.jit
    def _gated_res_nchw_fwd_kernel(
        x_ptr,
        y_ptr,
        alpha_ptr,
        out_ptr,
        B,
        C,
        L,
        BLOCK_L: tl.constexpr,
    ):
        bc = tl.program_id(0)
        l_pid = tl.program_id(1)
        c = bc % C
        l_offs = l_pid * BLOCK_L + tl.arange(0, BLOCK_L)
        mask = l_offs < L

        a_raw = tl.load(alpha_ptr + c).to(tl.float32)
        a = tl.sigmoid(a_raw)

        offs = bc.to(tl.int64) * L + l_offs
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = x + a * (y - x)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _gated_res_nchw_bwd_kernel(
        dout_ptr,
        x_ptr,
        y_ptr,
        alpha_ptr,
        dx_ptr,
        dy_ptr,
        da_part_ptr,
        B,
        C,
        L,
        BLOCK_L: tl.constexpr,
    ):
        bc = tl.program_id(0)
        l_pid = tl.program_id(1)
        b = bc // C
        c = bc % C
        l_offs = l_pid * BLOCK_L + tl.arange(0, BLOCK_L)
        mask = l_offs < L

        a_raw = tl.load(alpha_ptr + c).to(tl.float32)
        a = tl.sigmoid(a_raw)
        one_minus_a = 1.0 - a

        offs = bc.to(tl.int64) * L + l_offs
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        tl.store(dx_ptr + offs, one_minus_a * dout, mask=mask)
        tl.store(dy_ptr + offs, a * dout, mask=mask)

        num_l = tl.cdiv(L, BLOCK_L)
        da_val = tl.sum(tl.where(mask, dout * (y - x), 0.0), axis=0) * (a * one_minus_a)
        tl.store(da_part_ptr + (b * num_l + l_pid) * C + c, da_val)


def _ref_gated_residual(x: torch.Tensor, y: torch.Tensor, alpha_1d: torch.Tensor) -> torch.Tensor:
    a = torch.sigmoid(alpha_1d).view(1, -1, 1, 1)
    return (1.0 - a) * x + a * y


@torch.library.custom_op("care_ops::gated_res_nhwc_fwd", mutates_args=())
def _gated_res_nhwc_fwd_op(
    x_2d: torch.Tensor,
    y_2d: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> torch.Tensor:
    N, C = x_2d.shape
    x_c = x_2d.contiguous()
    y_c = y_2d.contiguous()
    a_c = alpha_1d.contiguous()
    out = torch.empty_like(x_c)
    block_c = 128 if C >= 128 else 64
    block_n = 16
    grid = (triton.cdiv(N, block_n), triton.cdiv(C, block_c))
    _gated_res_nhwc_fwd_kernel[grid](
        x_c, y_c, a_c, out, N, C, BLOCK_N=block_n, BLOCK_C=block_c, num_warps=4
    )
    return out


@_gated_res_nhwc_fwd_op.register_fake
def _gated_res_nhwc_fwd_fake(
    x_2d: torch.Tensor,
    y_2d: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(x_2d)


@torch.library.custom_op("care_ops::gated_res_nhwc_bwd", mutates_args=())
def _gated_res_nhwc_bwd_op(
    dout_2d: torch.Tensor,
    x_2d: torch.Tensor,
    y_2d: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x_2d.shape
    dout_c = dout_2d.contiguous()
    x_c = x_2d.contiguous()
    y_c = y_2d.contiguous()
    a_c = alpha_1d.contiguous()
    dx = torch.empty_like(x_c)
    dy = torch.empty_like(y_c)

    block_c = 128 if C >= 128 else 64
    block_n = 16
    target_n_ctas = 512 if N >= 8192 else max(1, min(128, N))
    rows_per_cta = max(block_n, (N + target_n_ctas - 1) // target_n_ctas)
    for bucket in (16, 64, 128, 256, 512, 1024):
        if rows_per_cta <= bucket:
            rows_per_cta = bucket
            break
    num_parts = triton.cdiv(N, rows_per_cta)
    da_part = torch.empty((num_parts, C), device=x_c.device, dtype=torch.float32)

    grid = (num_parts, triton.cdiv(C, block_c))
    _gated_res_nhwc_bwd_kernel[grid](
        dout_c, x_c, y_c, a_c, dx, dy, da_part,
        N, C, ROWS_PER_CTA=rows_per_cta, BLOCK_N=block_n, BLOCK_C=block_c, num_warps=4,
    )
    da = torch.empty((C,), device=x_c.device, dtype=alpha_1d.dtype)
    _reduce_1d_parts_kernel[(triton.cdiv(C, 128),)](
        da_part, da, num_parts, C, BLOCK_C=128
    )
    return dx, dy, da


@_gated_res_nhwc_bwd_op.register_fake
def _gated_res_nhwc_bwd_fake(
    dout_2d: torch.Tensor,
    x_2d: torch.Tensor,
    y_2d: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(x_2d), torch.empty_like(y_2d), torch.empty_like(alpha_1d)


def _nhwc_setup(ctx, inputs, output):
    x_2d, y_2d, alpha_1d = inputs
    ctx.save_for_backward(x_2d, y_2d, alpha_1d)


def _nhwc_bwd(ctx, grad_out):
    x_2d, y_2d, alpha_1d = ctx.saved_tensors
    return _gated_res_nhwc_bwd_op(grad_out, x_2d, y_2d, alpha_1d)


_gated_res_nhwc_fwd_op.register_autograd(_nhwc_bwd, setup_context=_nhwc_setup)


@torch.library.custom_op("care_ops::gated_res_nchw_fwd", mutates_args=())
def _gated_res_nchw_fwd_op(
    x_ncl: torch.Tensor,
    y_ncl: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> torch.Tensor:
    B, C, L = x_ncl.shape
    x_c = x_ncl.contiguous()
    y_c = y_ncl.contiguous()
    a_c = alpha_1d.contiguous()
    out = torch.empty_like(x_c)
    block_l = 64 if L <= 64 else 256
    _gated_res_nchw_fwd_kernel[(B * C, triton.cdiv(L, block_l))](
        x_c, y_c, a_c, out, B, C, L, BLOCK_L=block_l
    )
    return out


@_gated_res_nchw_fwd_op.register_fake
def _gated_res_nchw_fwd_fake(
    x_ncl: torch.Tensor,
    y_ncl: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(x_ncl)


@torch.library.custom_op("care_ops::gated_res_nchw_bwd", mutates_args=())
def _gated_res_nchw_bwd_op(
    dout_ncl: torch.Tensor,
    x_ncl: torch.Tensor,
    y_ncl: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, L = x_ncl.shape
    dout_c = dout_ncl.contiguous()
    x_c = x_ncl.contiguous()
    y_c = y_ncl.contiguous()
    a_c = alpha_1d.contiguous()
    dx = torch.empty_like(x_c)
    dy = torch.empty_like(y_c)
    block_l = 64 if L <= 64 else 256
    num_l = triton.cdiv(L, block_l)
    num_parts = B * num_l
    da_part = torch.empty((num_parts, C), device=x_c.device, dtype=torch.float32)
    _gated_res_nchw_bwd_kernel[(B * C, num_l)](
        dout_c, x_c, y_c, a_c, dx, dy, da_part, B, C, L, BLOCK_L=block_l
    )
    da = torch.empty((C,), device=x_c.device, dtype=alpha_1d.dtype)
    _reduce_1d_parts_kernel[(triton.cdiv(C, 128),)](
        da_part, da, num_parts, C, BLOCK_C=128
    )
    return dx, dy, da


@_gated_res_nchw_bwd_op.register_fake
def _gated_res_nchw_bwd_fake(
    dout_ncl: torch.Tensor,
    x_ncl: torch.Tensor,
    y_ncl: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.empty_like(x_ncl), torch.empty_like(y_ncl), torch.empty_like(alpha_1d)


def _nchw_setup(ctx, inputs, output):
    x_ncl, y_ncl, alpha_1d = inputs
    ctx.save_for_backward(x_ncl, y_ncl, alpha_1d)


def _nchw_bwd(ctx, grad_out):
    x_ncl, y_ncl, alpha_1d = ctx.saved_tensors
    return _gated_res_nchw_bwd_op(grad_out, x_ncl, y_ncl, alpha_1d)


_gated_res_nchw_fwd_op.register_autograd(_nchw_bwd, setup_context=_nchw_setup)


def gated_residual_fused(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha_1d: torch.Tensor,
) -> torch.Tensor:
    """Fused (1 - sigmoid(alpha)) * x + sigmoid(alpha) * y for 4D (B, C, H, W)."""
    if not (HAS_TRITON and x.is_cuda and x.dtype != torch.float64 and x.dtype == y.dtype):
        return _ref_gated_residual(x, y, alpha_1d)

    B, C, H, W = x.shape
    if x.is_contiguous(memory_format=torch.channels_last) and y.is_contiguous(
        memory_format=torch.channels_last
    ):
        x_2d = x.permute(0, 2, 3, 1).reshape(B * H * W, C)
        y_2d = y.permute(0, 2, 3, 1).reshape(B * H * W, C)
        out_2d = _gated_res_nhwc_fwd_op(x_2d, y_2d, alpha_1d)
        return out_2d.view(B, H, W, C).permute(0, 3, 1, 2)

    x_ncl = x.contiguous().view(B, C, H * W)
    y_ncl = y.contiguous().view(B, C, H * W)
    out_ncl = _gated_res_nchw_fwd_op(x_ncl, y_ncl, alpha_1d)
    return out_ncl.view(B, C, H, W)
