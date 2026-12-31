"""Fused Triton NHWC BatchNorm2d (+ optional ReLU) forward and backward operators.

Features:
- 2D-tiled [BLOCK_N, BLOCK_C] shifted-mean single-pass split-N statistics
  reduction (zero per-row divisions, 128-byte coalesced memory transactions,
  merged with Chan's parallel variance formula for full numerical accuracy).
- Exact PyTorch BatchNorm2d semantics (biased var for normalization, Bessel-corrected
  unbiased var for running_var update).
- Fused normalize + affine + ReLU in a single forward memory pass and 2D-tiled
  fused ReLU-masked BN backward without saving an extra ReLU mask tensor.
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
    def _bn_stats_part_2d_kernel(
        x_ptr,
        part_mean_ptr,
        part_m2_ptr,
        part_cnt_ptr,
        N,
        C,
        num_parts,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        g = tl.program_id(2)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        row_start = pid_n * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, N)
        cnt = tl.maximum(row_end - row_start, 0).to(tl.float32)

        x_g = x_ptr + g.to(tl.int64) * N * C
        part_idx = g * num_parts + pid_n
        out_off = part_idx * C + c_offs

        if cnt <= 0.0:
            tl.store(part_mean_ptr + out_off, tl.zeros([BLOCK_C], dtype=tl.float32), mask=c_mask)
            tl.store(part_m2_ptr + out_off, tl.zeros([BLOCK_C], dtype=tl.float32), mask=c_mask)
            if pid_c == 0:
                tl.store(part_cnt_ptr + part_idx, 0.0)
            return

        # Anchor shift from first row to eliminate catastrophic cancellation with zero per-row divisions
        shift = tl.load(x_g + row_start.to(tl.int64) * C + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        sum_dx = tl.zeros([BLOCK_C], dtype=tl.float32)
        sum_dx2 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for r in range(row_start, row_end, BLOCK_N):
            n_offs = r + tl.arange(0, BLOCK_N)
            n_mask = n_offs < row_end
            mask = n_mask[:, None] & c_mask[None, :]
            x = tl.load(
                x_g + n_offs[:, None].to(tl.int64) * C + c_offs[None, :], mask=mask, other=0.0
            ).to(tl.float32)
            dx = tl.where(mask, x - shift[None, :], 0.0)
            sum_dx += tl.sum(dx, axis=0)
            sum_dx2 += tl.sum(dx * dx, axis=0)

        mean = shift + sum_dx / cnt
        m2 = tl.maximum(sum_dx2 - (sum_dx * sum_dx) / cnt, 0.0)

        tl.store(part_mean_ptr + out_off, mean, mask=c_mask)
        tl.store(part_m2_ptr + out_off, m2, mask=c_mask)
        if pid_c == 0:
            tl.store(part_cnt_ptr + part_idx, cnt)

    @triton.jit
    def _bn_welford_merge_kernel(
        part_mean_ptr,
        part_m2_ptr,
        part_cnt_ptr,
        running_mean_ptr,
        running_var_ptr,
        out_mean_ptr,
        out_invstd_ptr,
        G,
        num_parts,
        C,
        momentum,
        eps,
        UPDATE_RUNNING: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        avg_mean = tl.zeros([BLOCK_C], dtype=tl.float32)
        avg_var_unb = tl.zeros([BLOCK_C], dtype=tl.float32)

        for g in range(0, G):
            mean_a = tl.zeros([BLOCK_C], dtype=tl.float32)
            m2_a = tl.zeros([BLOCK_C], dtype=tl.float32)
            cnt_a = 0.0

            base_p = g * num_parts
            for p in range(0, num_parts):
                p_idx = base_p + p
                cnt_b = tl.load(part_cnt_ptr + p_idx)
                if cnt_b > 0.0:
                    off = p_idx * C + c_offs
                    mean_b = tl.load(part_mean_ptr + off, mask=c_mask, other=0.0)
                    m2_b = tl.load(part_m2_ptr + off, mask=c_mask, other=0.0)
                    new_cnt = cnt_a + cnt_b
                    delta = mean_b - mean_a
                    mean_a = mean_a + delta * (cnt_b / new_cnt)
                    m2_a = m2_a + m2_b + delta * delta * (cnt_a * cnt_b / new_cnt)
                    cnt_a = new_cnt

            var_biased = m2_a / cnt_a
            invstd = tl.rsqrt(var_biased + eps)
            g_off = g * C + c_offs
            tl.store(out_mean_ptr + g_off, mean_a, mask=c_mask)
            tl.store(out_invstd_ptr + g_off, invstd, mask=c_mask)

            if UPDATE_RUNNING:
                var_unbiased = tl.where(cnt_a > 1.0, m2_a / (cnt_a - 1.0), var_biased)
                avg_mean += mean_a
                avg_var_unb += var_unbiased

        if UPDATE_RUNNING:
            inv_g = 1.0 / G
            rm = tl.load(running_mean_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            rv = tl.load(running_var_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            new_rm = (1.0 - momentum) * rm + momentum * (avg_mean * inv_g)
            new_rv = (1.0 - momentum) * rv + momentum * (avg_var_unb * inv_g)
            tl.store(running_mean_ptr + c_offs, new_rm, mask=c_mask)
            tl.store(running_var_ptr + c_offs, new_rv, mask=c_mask)

    @triton.jit
    def _bn_transform_fwd_kernel(
        x_ptr,
        y_ptr,
        w_ptr,
        b_ptr,
        mean_ptr,
        invstd_ptr,
        N,
        C,
        APPLY_RELU: tl.constexpr,
        HAS_AFFINE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        g = tl.program_id(2)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        n_mask = n_offs < N
        c_mask = c_offs < C
        mask = n_mask[:, None] & c_mask[None, :]

        g_c = g * C + c_offs
        mean = tl.load(mean_ptr + g_c, mask=c_mask, other=0.0).to(tl.float32)
        invstd = tl.load(invstd_ptr + g_c, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_AFFINE:
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            b = tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            scale = w * invstd
            shift = b - mean * scale
        else:
            scale = invstd
            shift = -mean * invstd

        base = g.to(tl.int64) * N * C
        offs = base + n_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * scale[None, :] + shift[None, :]
        if APPLY_RELU:
            y = tl.maximum(y, 0.0)
        tl.store(y_ptr + offs, y, mask=mask)

    @triton.jit
    def _bn_bwd_reduce_part_2d_kernel(
        dy_ptr,
        x_ptr,
        y_ptr,
        mean_ptr,
        invstd_ptr,
        sum_dy_part_ptr,
        sum_dy_xhat_part_ptr,
        N,
        C,
        num_parts,
        ROWS_PER_CTA: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        g = tl.program_id(2)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        g_c = g * C + c_offs
        mean = tl.load(mean_ptr + g_c, mask=c_mask, other=0.0).to(tl.float32)
        invstd = tl.load(invstd_ptr + g_c, mask=c_mask, other=1.0).to(tl.float32)

        row_start = pid_n * ROWS_PER_CTA
        row_end = tl.minimum(row_start + ROWS_PER_CTA, N)

        s_dy = tl.zeros([BLOCK_C], dtype=tl.float32)
        s_dy_xhat = tl.zeros([BLOCK_C], dtype=tl.float32)
        base = g.to(tl.int64) * N * C

        for r in range(row_start, row_end, BLOCK_N):
            n_offs = r + tl.arange(0, BLOCK_N)
            n_mask = n_offs < row_end
            mask = n_mask[:, None] & c_mask[None, :]
            offs = base + n_offs[:, None].to(tl.int64) * C + c_offs[None, :]

            dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if APPLY_RELU:
                y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.where(y > 0.0, dy, 0.0)
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            x_hat = (x - mean[None, :]) * invstd[None, :]
            s_dy += tl.sum(tl.where(mask, dy, 0.0), axis=0)
            s_dy_xhat += tl.sum(tl.where(mask, dy * x_hat, 0.0), axis=0)

        out_off = (g * num_parts + pid_n) * C + c_offs
        tl.store(sum_dy_part_ptr + out_off, s_dy, mask=c_mask)
        tl.store(sum_dy_xhat_part_ptr + out_off, s_dy_xhat, mask=c_mask)

    @triton.jit
    def _bn_bwd_reduce_final_kernel(
        sum_dy_part_ptr,
        sum_dy_xhat_part_ptr,
        dw_ptr,
        db_ptr,
        mean_dy_ptr,
        mean_dy_xhat_ptr,
        G,
        num_parts,
        N,
        C,
        HAS_AFFINE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        inv_n = 1.0 / N
        tot_dy = tl.zeros([BLOCK_C], dtype=tl.float32)
        tot_dy_xhat = tl.zeros([BLOCK_C], dtype=tl.float32)

        for g in range(0, G):
            s_dy = tl.zeros([BLOCK_C], dtype=tl.float32)
            s_dy_xhat = tl.zeros([BLOCK_C], dtype=tl.float32)
            base_p = g * num_parts
            for p in range(0, num_parts):
                off = (base_p + p) * C + c_offs
                s_dy += tl.load(sum_dy_part_ptr + off, mask=c_mask, other=0.0)
                s_dy_xhat += tl.load(sum_dy_xhat_part_ptr + off, mask=c_mask, other=0.0)
            g_off = g * C + c_offs
            tl.store(mean_dy_ptr + g_off, s_dy * inv_n, mask=c_mask)
            tl.store(mean_dy_xhat_ptr + g_off, s_dy_xhat * inv_n, mask=c_mask)
            tot_dy += s_dy
            tot_dy_xhat += s_dy_xhat

        if HAS_AFFINE:
            tl.store(dw_ptr + c_offs, tot_dy_xhat, mask=c_mask)
            tl.store(db_ptr + c_offs, tot_dy, mask=c_mask)

    @triton.jit
    def _bn_bwd_dx_kernel(
        dy_ptr,
        x_ptr,
        y_ptr,
        w_ptr,
        mean_ptr,
        invstd_ptr,
        mean_dy_ptr,
        mean_dy_xhat_ptr,
        dx_ptr,
        N,
        C,
        TRAINING: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        HAS_AFFINE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        g = tl.program_id(2)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        n_mask = n_offs < N
        c_mask = c_offs < C
        mask = n_mask[:, None] & c_mask[None, :]

        g_c = g * C + c_offs
        invstd = tl.load(invstd_ptr + g_c, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_AFFINE:
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=1.0).to(tl.float32)
            scale = w * invstd
        else:
            scale = invstd

        base = g.to(tl.int64) * N * C
        offs = base + n_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if APPLY_RELU:
            y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.where(y > 0.0, dy, 0.0)

        if TRAINING:
            mean = tl.load(mean_ptr + g_c, mask=c_mask, other=0.0).to(tl.float32)
            m_dy = tl.load(mean_dy_ptr + g_c, mask=c_mask, other=0.0).to(tl.float32)
            m_dy_xh = tl.load(mean_dy_xhat_ptr + g_c, mask=c_mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            x_hat = (x - mean[None, :]) * invstd[None, :]
            dx = (dy - m_dy[None, :] - x_hat * m_dy_xh[None, :]) * scale[None, :]
        else:
            dx = dy * scale[None, :]

        tl.store(dx_ptr + offs, dx, mask=mask)


def _choose_bn_tiling(N: int, C: int, G: int = 1) -> tuple[int, int, int]:
    block_c = 16 if C <= 16 else (32 if C <= 32 else (64 if C <= 64 else 128))
    # Keep BLOCK_N * BLOCK_C around 2048 elements for high vectorization & register reuse
    block_n = 128 if block_c == 16 else (64 if block_c == 32 else (32 if block_c == 64 else 16))
    c_tiles = (C + block_c - 1) // block_c
    target_n_ctas = max(32, (512 + (c_tiles * G) - 1) // (c_tiles * G))
    target_n_ctas = min(target_n_ctas, 512)
    rows_per_cta = max(block_n, (N + target_n_ctas - 1) // target_n_ctas)
    for bucket in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        if rows_per_cta <= bucket:
            rows_per_cta = bucket
            break
    return block_c, block_n, rows_per_cta


@torch.library.custom_op(
    "care_ops::bn_stats_update", mutates_args=("running_mean", "running_var")
)
def _bn_stats_update_op(
    x_3d: torch.Tensor,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    momentum: float,
    eps: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    G, N, C = x_3d.shape
    x_c = x_3d.contiguous()
    block_c, block_n, rows_per_cta = _choose_bn_tiling(N, C, G)
    num_parts = triton.cdiv(N, rows_per_cta)
    c_tiles = triton.cdiv(C, block_c)

    part_mean = torch.empty((G * num_parts, C), device=x_c.device, dtype=torch.float32)
    part_m2 = torch.empty((G * num_parts, C), device=x_c.device, dtype=torch.float32)
    part_cnt = torch.empty((G * num_parts,), device=x_c.device, dtype=torch.float32)

    _bn_stats_part_2d_kernel[(num_parts, c_tiles, G)](
        x_c, part_mean, part_m2, part_cnt, N, C, num_parts,
        ROWS_PER_CTA=rows_per_cta, BLOCK_N=block_n, BLOCK_C=block_c, num_warps=4,
    )

    out_mean = torch.empty((G, C), device=x_c.device, dtype=torch.float32)
    out_invstd = torch.empty((G, C), device=x_c.device, dtype=torch.float32)
    update_running = running_mean is not None and running_var is not None
    rm = running_mean if update_running else out_mean
    rv = running_var if update_running else out_invstd

    _bn_welford_merge_kernel[(c_tiles,)](
        part_mean, part_m2, part_cnt, rm, rv, out_mean, out_invstd,
        G, num_parts, C, momentum, eps,
        UPDATE_RUNNING=update_running, BLOCK_C=block_c, num_warps=4,
    )
    return out_mean, out_invstd


@_bn_stats_update_op.register_fake
def _bn_stats_update_fake(
    x_3d: torch.Tensor,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    momentum: float,
    eps: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    G, _N, C = x_3d.shape
    return (
        torch.empty((G, C), device=x_3d.device, dtype=torch.float32),
        torch.empty((G, C), device=x_3d.device, dtype=torch.float32),
    )


@torch.library.custom_op("care_ops::bn_relu_apply_fwd", mutates_args=())
def _bn_relu_apply_fwd_op(
    x_3d: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    training: bool,
    apply_relu: bool,
) -> torch.Tensor:
    G, N, C = x_3d.shape
    x_c = x_3d.contiguous()
    y = torch.empty_like(x_c)
    has_affine = weight is not None
    w_c = weight.contiguous() if has_affine else x_c
    b_c = bias.contiguous() if has_affine else x_c

    block_c = 16 if C <= 16 else (32 if C <= 32 else (64 if C <= 64 else 128))
    block_n = 256 if block_c == 16 else (128 if block_c == 32 else (32 if block_c == 64 else 16))
    grid = (triton.cdiv(N, block_n), triton.cdiv(C, block_c), G)
    _bn_transform_fwd_kernel[grid](
        x_c, y, w_c, b_c, mean, invstd, N, C,
        APPLY_RELU=apply_relu, HAS_AFFINE=has_affine,
        BLOCK_N=block_n, BLOCK_C=block_c, num_warps=4,
    )
    return y


@_bn_relu_apply_fwd_op.register_fake
def _bn_relu_apply_fwd_fake(
    x_3d: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    training: bool,
    apply_relu: bool,
) -> torch.Tensor:
    return torch.empty_like(x_3d)


@torch.library.custom_op("care_ops::bn_relu_apply_bwd", mutates_args=())
def _bn_relu_apply_bwd_op(
    dy_3d: torch.Tensor,
    x_3d: torch.Tensor,
    y_3d: torch.Tensor,
    weight: torch.Tensor | None,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    training: bool,
    apply_relu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    G, N, C = x_3d.shape
    dy_c = dy_3d.contiguous()
    x_c = x_3d.contiguous()
    y_c = y_3d.contiguous()
    has_affine = weight is not None

    block_c, block_n, rows_per_cta = _choose_bn_tiling(N, C, G)
    num_parts = triton.cdiv(N, rows_per_cta)
    c_tiles = triton.cdiv(C, block_c)

    sum_dy_part = torch.empty((G * num_parts, C), device=x_c.device, dtype=torch.float32)
    sum_dy_xh_part = torch.empty((G * num_parts, C), device=x_c.device, dtype=torch.float32)

    _bn_bwd_reduce_part_2d_kernel[(num_parts, c_tiles, G)](
        dy_c, x_c, y_c, mean, invstd, sum_dy_part, sum_dy_xh_part,
        N, C, num_parts, ROWS_PER_CTA=rows_per_cta, APPLY_RELU=apply_relu,
        BLOCK_N=block_n, BLOCK_C=block_c, num_warps=4,
    )

    mean_dy = torch.empty((G, C), device=x_c.device, dtype=torch.float32)
    mean_dy_xh = torch.empty((G, C), device=x_c.device, dtype=torch.float32)
    if has_affine:
        dw = torch.empty((C,), device=x_c.device, dtype=weight.dtype)
        db = torch.empty((C,), device=x_c.device, dtype=weight.dtype)
    else:
        dw = torch.empty((0,), device=x_c.device, dtype=x_c.dtype)
        db = torch.empty((0,), device=x_c.device, dtype=x_c.dtype)

    _bn_bwd_reduce_final_kernel[(c_tiles,)](
        sum_dy_part, sum_dy_xh_part, dw, db, mean_dy, mean_dy_xh,
        G, num_parts, N, C, HAS_AFFINE=has_affine, BLOCK_C=block_c, num_warps=4,
    )

    dx = torch.empty_like(x_c)
    w_c = weight.contiguous() if has_affine else x_c
    dx_block_n = 256 if block_c == 16 else (128 if block_c == 32 else block_n)
    _bn_bwd_dx_kernel[(triton.cdiv(N, dx_block_n), c_tiles, G)](
        dy_c, x_c, y_c, w_c, mean, invstd, mean_dy, mean_dy_xh, dx,
        N, C, TRAINING=training, APPLY_RELU=apply_relu, HAS_AFFINE=has_affine,
        BLOCK_N=dx_block_n, BLOCK_C=block_c, num_warps=4,
    )
    return dx, dw, db


@_bn_relu_apply_bwd_op.register_fake
def _bn_relu_apply_bwd_fake(
    dy_3d: torch.Tensor,
    x_3d: torch.Tensor,
    y_3d: torch.Tensor,
    weight: torch.Tensor | None,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    training: bool,
    apply_relu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    C = x_3d.shape[2]
    if weight is not None:
        return (
            torch.empty_like(x_3d),
            torch.empty((C,), device=x_3d.device, dtype=weight.dtype),
            torch.empty((C,), device=x_3d.device, dtype=weight.dtype),
        )
    return (
        torch.empty_like(x_3d),
        torch.empty((0,), device=x_3d.device, dtype=x_3d.dtype),
        torch.empty((0,), device=x_3d.device, dtype=x_3d.dtype),
    )


def _bn_apply_setup(ctx, inputs, output):
    x_3d, weight, _bias, mean, invstd, training, apply_relu = inputs
    ctx.training = training
    ctx.apply_relu = apply_relu
    ctx.has_affine = weight is not None
    if weight is not None:
        ctx.save_for_backward(x_3d, output, weight, mean, invstd)
    else:
        ctx.save_for_backward(x_3d, output, mean, invstd)


def _bn_apply_bwd(ctx, grad_out):
    if ctx.has_affine:
        x_3d, y_3d, weight, mean, invstd = ctx.saved_tensors
        dx, dw, db = _bn_relu_apply_bwd_op(
            grad_out, x_3d, y_3d, weight, mean, invstd, ctx.training, ctx.apply_relu
        )
        return dx, dw, db, None, None, None, None
    x_3d, y_3d, mean, invstd = ctx.saved_tensors
    dx, _, _ = _bn_relu_apply_bwd_op(
        grad_out, x_3d, y_3d, None, mean, invstd, ctx.training, ctx.apply_relu
    )
    return dx, None, None, None, None, None, None


_bn_relu_apply_fwd_op.register_autograd(_bn_apply_bwd, setup_context=_bn_apply_setup)


def fused_bn2d_relu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    num_batches_tracked: torch.Tensor | None,
    training: bool,
    momentum: float = 0.1,
    eps: float = 1e-5,
    apply_relu: bool = True,
    bn_group_size: int = 0,
) -> torch.Tensor:
    """Fused NHWC BatchNorm2d + optional ReLU + optional Ghost BN (bn_group_size)."""
    if not (
        HAS_TRITON
        and x.is_cuda
        and x.ndim == 4
        and x.dtype != torch.float64
        and x.is_contiguous(memory_format=torch.channels_last)
        and (not training or (x.shape[0] * x.shape[2] * x.shape[3]) > 1)
    ):
        out = torch.nn.functional.batch_norm(
            x, running_mean, running_var, weight, bias, training, momentum, eps
        )
        if training and num_batches_tracked is not None:
            num_batches_tracked.add_(1)
        return torch.nn.functional.relu(out) if apply_relu else out

    B, C, H, W = x.shape
    if training and bn_group_size > 0 and B > bn_group_size and (B % bn_group_size == 0):
        G = B // bn_group_size
    else:
        G = 1
    N_g = (B // G) * H * W
    x_3d = x.permute(0, 2, 3, 1).reshape(G, N_g, C)

    eff_momentum = momentum
    if training and num_batches_tracked is not None:
        num_batches_tracked.add_(1)
        if momentum is None:
            eff_momentum = 1.0 / float(num_batches_tracked.item())
    elif eff_momentum is None:
        eff_momentum = 0.0

    with torch.no_grad():
        if training:
            mean, invstd = _bn_stats_update_op(
                x_3d, running_mean, running_var, float(eff_momentum), float(eps), True
            )
        else:
            assert running_mean is not None and running_var is not None
            mean = running_mean.to(torch.float32).unsqueeze(0)
            invstd = torch.rsqrt(running_var.to(torch.float32) + float(eps)).unsqueeze(0)

    y_3d = _bn_relu_apply_fwd_op(
        x_3d, weight, bias, mean, invstd, bool(training), bool(apply_relu)
    )
    return y_3d.view(B, H, W, C).permute(0, 3, 1, 2)
