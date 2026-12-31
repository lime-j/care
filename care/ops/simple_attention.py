"""Fused Triton Flash-Linear-Attention Core for CaReNet SimpleAttention.

Given contiguous (B, L, 2*S) kq_raw and (B, L, 2*D) hz_raw:
    k, q = split(kq_raw, S, dim=-1)
    v, z = split(hz_raw, D, dim=-1)
    k_act = silu(k)
    q_act = silu(q)
    global_state = v^T @ k_act                    # [B, D, S]
    attn_out     = (q_act @ global_state^T) / sqrt(S)  # [B, L, D]
    y            = attn_out * silu(z)             # [B, L, D]

Forward fuses all SiLU activations, both matrix multiplications, scaling, and
gating into a SINGLE Triton kernel with Tensor Core tl.dot and zero HBM
materialization of k_act, q_act, attn_out, or z_act.
Backward fuses all gradients (including external d_global_state from the stage
classification head!) into TWO Triton kernels with in-register recomputation.
"""

from __future__ import annotations

import math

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
    def _simple_attn_fwd_kernel(
        kq_ptr,
        hz_ptr,
        y_ptr,
        state_ptr,
        B,
        L,
        D,
        S,
        scale,
        stride_kq_b,
        stride_kq_l,
        stride_hz_b,
        stride_hz_l,
        stride_y_b,
        stride_y_l,
        stride_st_b,
        stride_st_d,
        IS_FP32: tl.constexpr,
        USE_TF32: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        b = tl.program_id(0)
        d_pid = tl.program_id(1)

        d_offs = d_pid * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        s_offs = tl.arange(0, BLOCK_S)
        s_mask = s_offs < S

        b_i64 = b.to(tl.int64)
        kq_base = kq_ptr + b_i64 * stride_kq_b
        hz_base = hz_ptr + b_i64 * stride_hz_b
        y_base = y_ptr + b_i64 * stride_y_b
        st_base = state_ptr + b_i64 * stride_st_b

        dot_dtype = tl.float32 if IS_FP32 else kq_ptr.dtype.element_ty
        acc = tl.zeros([BLOCK_D, BLOCK_S], dtype=tl.float32)

        # Pass 1: global_state[d, s] = sum_l v[l, d] * silu(k[l, s])
        for l_start in range(0, L, BLOCK_L):
            l_offs = l_start + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L

            # Load v: [BLOCK_D, BLOCK_L] (transposed read from [L, 2*D])
            v_ptrs = hz_base + l_offs[None, :] * stride_hz_l + d_offs[:, None]
            v = tl.load(v_ptrs, mask=d_mask[:, None] & l_mask[None, :], other=0.0)

            # Load k_raw: [BLOCK_L, BLOCK_S]
            k_ptrs = kq_base + l_offs[:, None] * stride_kq_l + s_offs[None, :]
            k_raw = tl.load(k_ptrs, mask=l_mask[:, None] & s_mask[None, :], other=0.0).to(
                tl.float32
            )
            k_act = tl.where(
                l_mask[:, None] & s_mask[None, :], k_raw * tl.sigmoid(k_raw), 0.0
            )

            if IS_FP32:
                if USE_TF32:
                    acc = tl.dot(v.to(tl.float32), k_act, acc=acc, input_precision="tf32")
                else:
                    acc = tl.dot(v.to(tl.float32), k_act, acc=acc, input_precision="ieee")
            else:
                acc = tl.dot(v.to(dot_dtype), k_act.to(dot_dtype), acc=acc)

        # Store global_state: [B, D, S]
        st_ptrs = st_base + d_offs[:, None] * stride_st_d + s_offs[None, :]
        tl.store(st_ptrs, acc, mask=d_mask[:, None] & s_mask[None, :])

        # Prepare state^T * scale: [BLOCK_S, BLOCK_D]
        st_scaled_t = tl.trans(acc * scale)
        if not IS_FP32:
            st_scaled_t = st_scaled_t.to(dot_dtype)

        # Pass 2: y[l, d] = (silu(q[l, s]) @ (state^T * scale)[s, d]) * silu(z[l, d])
        for l_start in range(0, L, BLOCK_L):
            l_offs = l_start + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L

            q_ptrs = kq_base + l_offs[:, None] * stride_kq_l + (S + s_offs)[None, :]
            q_raw = tl.load(q_ptrs, mask=l_mask[:, None] & s_mask[None, :], other=0.0).to(
                tl.float32
            )
            q_act = tl.where(
                l_mask[:, None] & s_mask[None, :], q_raw * tl.sigmoid(q_raw), 0.0
            )

            if IS_FP32:
                if USE_TF32:
                    attn = tl.dot(q_act, st_scaled_t, input_precision="tf32")
                else:
                    attn = tl.dot(q_act, st_scaled_t, input_precision="ieee")
            else:
                attn = tl.dot(q_act.to(dot_dtype), st_scaled_t)

            z_ptrs = hz_base + l_offs[:, None] * stride_hz_l + (D + d_offs)[None, :]
            z_raw = tl.load(z_ptrs, mask=l_mask[:, None] & d_mask[None, :], other=0.0).to(
                tl.float32
            )
            z_act = z_raw * tl.sigmoid(z_raw)
            y = attn * z_act

            y_ptrs = y_base + l_offs[:, None] * stride_y_l + d_offs[None, :]
            tl.store(y_ptrs, y, mask=l_mask[:, None] & d_mask[None, :])

    @triton.jit
    def _simple_attn_bwd_hz_kernel(
        dy_ptr,
        dstate_ext_ptr,
        kq_ptr,
        hz_ptr,
        state_ptr,
        dhz_ptr,
        dstate_tot_ptr,
        B,
        L,
        D,
        S,
        scale,
        stride_kq_b,
        stride_kq_l,
        stride_hz_b,
        stride_hz_l,
        stride_y_b,
        stride_y_l,
        stride_st_b,
        stride_st_d,
        HAS_DSTATE: tl.constexpr,
        IS_FP32: tl.constexpr,
        USE_TF32: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """Compute dz_raw, dstate_total[b, d, s], and dv[b, l, d] in a single kernel."""
        b = tl.program_id(0)
        d_pid = tl.program_id(1)

        d_offs = d_pid * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        s_offs = tl.arange(0, BLOCK_S)
        s_mask = s_offs < S

        b_i64 = b.to(tl.int64)
        kq_base = kq_ptr + b_i64 * stride_kq_b
        hz_base = hz_ptr + b_i64 * stride_hz_b
        dy_base = dy_ptr + b_i64 * stride_y_b
        dhz_base = dhz_ptr + b_i64 * stride_hz_b
        st_base = state_ptr + b_i64 * stride_st_b
        dst_tot_base = dstate_tot_ptr + b_i64 * stride_st_b

        dot_dtype = tl.float32 if IS_FP32 else kq_ptr.dtype.element_ty

        # Load state[d, s] once
        st_ptrs = st_base + d_offs[:, None] * stride_st_d + s_offs[None, :]
        state = tl.load(st_ptrs, mask=d_mask[:, None] & s_mask[None, :], other=0.0).to(
            tl.float32
        )
        st_scaled_t = tl.trans(state * scale)
        if not IS_FP32:
            st_scaled_t = st_scaled_t.to(dot_dtype)

        if HAS_DSTATE:
            dst_ext_ptrs = (
                dstate_ext_ptr
                + b_i64 * stride_st_b
                + d_offs[:, None] * stride_st_d
                + s_offs[None, :]
            )
            dstate_acc = tl.load(
                dst_ext_ptrs, mask=d_mask[:, None] & s_mask[None, :], other=0.0
            ).to(tl.float32)
        else:
            dstate_acc = tl.zeros([BLOCK_D, BLOCK_S], dtype=tl.float32)

        # Pass 1: recompute attn = q_act @ state^T * scale, write dz_raw, accumulate dstate += (da^T @ q_act) * scale
        for l_start in range(0, L, BLOCK_L):
            l_offs = l_start + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L
            ld_mask = l_mask[:, None] & d_mask[None, :]
            ls_mask = l_mask[:, None] & s_mask[None, :]

            q_ptrs = kq_base + l_offs[:, None] * stride_kq_l + (S + s_offs)[None, :]
            q_raw = tl.load(q_ptrs, mask=ls_mask, other=0.0).to(tl.float32)
            q_act = tl.where(ls_mask, q_raw * tl.sigmoid(q_raw), 0.0)

            if IS_FP32:
                if USE_TF32:
                    attn = tl.dot(q_act, st_scaled_t, input_precision="tf32")
                else:
                    attn = tl.dot(q_act, st_scaled_t, input_precision="ieee")
            else:
                attn = tl.dot(q_act.to(dot_dtype), st_scaled_t)

            dy_ptrs = dy_base + l_offs[:, None] * stride_y_l + d_offs[None, :]
            dy = tl.load(dy_ptrs, mask=ld_mask, other=0.0).to(tl.float32)

            z_ptrs = hz_base + l_offs[:, None] * stride_hz_l + (D + d_offs)[None, :]
            z_raw = tl.load(z_ptrs, mask=ld_mask, other=0.0).to(tl.float32)
            sig_z = tl.sigmoid(z_raw)
            z_act = z_raw * sig_z
            silu_grad_z = sig_z * (1.0 + z_raw * (1.0 - sig_z))

            dz_raw = dy * attn * silu_grad_z
            dz_ptrs = dhz_base + l_offs[:, None] * stride_hz_l + (D + d_offs)[None, :]
            tl.store(dz_ptrs, dz_raw, mask=ld_mask)

            da_scaled = tl.where(ld_mask, (dy * z_act) * scale, 0.0)
            if IS_FP32:
                if USE_TF32:
                    dstate_acc = tl.dot(
                        tl.trans(da_scaled), q_act, acc=dstate_acc, input_precision="tf32"
                    )
                else:
                    dstate_acc = tl.dot(
                        tl.trans(da_scaled), q_act, acc=dstate_acc, input_precision="ieee"
                    )
            else:
                dstate_acc = tl.dot(
                    tl.trans(da_scaled.to(dot_dtype)),
                    q_act.to(dot_dtype),
                    acc=dstate_acc,
                )

        # Store dstate_total[b, d, s] for Pass 2 (dk, dq)
        dst_tot_ptrs = dst_tot_base + d_offs[:, None] * stride_st_d + s_offs[None, :]
        tl.store(dst_tot_ptrs, dstate_acc, mask=d_mask[:, None] & s_mask[None, :])

        # Pass 2: dv[l, d] = silu(k[l, s]) @ dstate_total^T[s, d]
        dstate_t = tl.trans(dstate_acc)
        if not IS_FP32:
            dstate_t = dstate_t.to(dot_dtype)

        for l_start in range(0, L, BLOCK_L):
            l_offs = l_start + tl.arange(0, BLOCK_L)
            l_mask = l_offs < L
            ld_mask = l_mask[:, None] & d_mask[None, :]
            ls_mask = l_mask[:, None] & s_mask[None, :]

            k_ptrs = kq_base + l_offs[:, None] * stride_kq_l + s_offs[None, :]
            k_raw = tl.load(k_ptrs, mask=ls_mask, other=0.0).to(tl.float32)
            k_act = tl.where(ls_mask, k_raw * tl.sigmoid(k_raw), 0.0)

            if IS_FP32:
                if USE_TF32:
                    dv = tl.dot(k_act, dstate_t, input_precision="tf32")
                else:
                    dv = tl.dot(k_act, dstate_t, input_precision="ieee")
            else:
                dv = tl.dot(k_act.to(dot_dtype), dstate_t)

            dv_ptrs = dhz_base + l_offs[:, None] * stride_hz_l + d_offs[None, :]
            tl.store(dv_ptrs, dv, mask=ld_mask)

    @triton.jit
    def _simple_attn_bwd_kq_kernel(
        dy_ptr,
        kq_ptr,
        hz_ptr,
        state_ptr,
        dstate_tot_ptr,
        dkq_ptr,
        B,
        L,
        D,
        S,
        scale,
        stride_kq_b,
        stride_kq_l,
        stride_hz_b,
        stride_hz_l,
        stride_y_b,
        stride_y_l,
        stride_st_b,
        stride_st_d,
        IS_FP32: tl.constexpr,
        USE_TF32: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """Compute dk_raw and dq_raw by reducing over D tiles in a single kernel."""
        b = tl.program_id(0)
        l_pid = tl.program_id(1)

        l_offs = l_pid * BLOCK_L + tl.arange(0, BLOCK_L)
        l_mask = l_offs < L
        s_offs = tl.arange(0, BLOCK_S)
        s_mask = s_offs < S
        ls_mask = l_mask[:, None] & s_mask[None, :]

        b_i64 = b.to(tl.int64)
        kq_base = kq_ptr + b_i64 * stride_kq_b
        dkq_base = dkq_ptr + b_i64 * stride_kq_b
        hz_base = hz_ptr + b_i64 * stride_hz_b
        dy_base = dy_ptr + b_i64 * stride_y_b
        st_base = state_ptr + b_i64 * stride_st_b
        dst_base = dstate_tot_ptr + b_i64 * stride_st_b

        dot_dtype = tl.float32 if IS_FP32 else kq_ptr.dtype.element_ty
        dk_acc = tl.zeros([BLOCK_L, BLOCK_S], dtype=tl.float32)
        dq_acc = tl.zeros([BLOCK_L, BLOCK_S], dtype=tl.float32)

        for d_start in range(0, D, BLOCK_D):
            d_offs = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            ld_mask = l_mask[:, None] & d_mask[None, :]
            ds_mask = d_mask[:, None] & s_mask[None, :]

            # dk_act[l, s] += v[l, d] @ dstate_tot[d, s]
            v_ptrs = hz_base + l_offs[:, None] * stride_hz_l + d_offs[None, :]
            v = tl.load(v_ptrs, mask=ld_mask, other=0.0)
            dst_ptrs = dst_base + d_offs[:, None] * stride_st_d + s_offs[None, :]
            dstate_tot = tl.load(dst_ptrs, mask=ds_mask, other=0.0)

            if IS_FP32:
                if USE_TF32:
                    dk_acc = tl.dot(
                        v.to(tl.float32),
                        dstate_tot.to(tl.float32),
                        acc=dk_acc,
                        input_precision="tf32",
                    )
                else:
                    dk_acc = tl.dot(
                        v.to(tl.float32),
                        dstate_tot.to(tl.float32),
                        acc=dk_acc,
                        input_precision="ieee",
                    )
            else:
                dk_acc = tl.dot(v.to(dot_dtype), dstate_tot.to(dot_dtype), acc=dk_acc)

            # dq_act[l, s] += (dy[l, d] * silu(z[l, d])) @ state[d, s] * scale
            dy_ptrs = dy_base + l_offs[:, None] * stride_y_l + d_offs[None, :]
            dy = tl.load(dy_ptrs, mask=ld_mask, other=0.0).to(tl.float32)
            z_ptrs = hz_base + l_offs[:, None] * stride_hz_l + (D + d_offs)[None, :]
            z_raw = tl.load(z_ptrs, mask=ld_mask, other=0.0).to(tl.float32)
            da = tl.where(ld_mask, dy * (z_raw * tl.sigmoid(z_raw)), 0.0)

            st_ptrs = st_base + d_offs[:, None] * stride_st_d + s_offs[None, :]
            state = tl.load(st_ptrs, mask=ds_mask, other=0.0)

            if IS_FP32:
                if USE_TF32:
                    dq_acc = tl.dot(
                        da, state.to(tl.float32), acc=dq_acc, input_precision="tf32"
                    )
                else:
                    dq_acc = tl.dot(
                        da, state.to(tl.float32), acc=dq_acc, input_precision="ieee"
                    )
            else:
                dq_acc = tl.dot(da.to(dot_dtype), state.to(dot_dtype), acc=dq_acc)

        # Apply SiLU backward to k_raw and q_raw in registers
        k_ptrs = kq_base + l_offs[:, None] * stride_kq_l + s_offs[None, :]
        k_raw = tl.load(k_ptrs, mask=ls_mask, other=0.0).to(tl.float32)
        sig_k = tl.sigmoid(k_raw)
        dk_raw = dk_acc * (sig_k * (1.0 + k_raw * (1.0 - sig_k)))
        tl.store(
            dkq_base + l_offs[:, None] * stride_kq_l + s_offs[None, :],
            dk_raw,
            mask=ls_mask,
        )

        q_ptrs = kq_base + l_offs[:, None] * stride_kq_l + (S + s_offs)[None, :]
        q_raw = tl.load(q_ptrs, mask=ls_mask, other=0.0).to(tl.float32)
        sig_q = tl.sigmoid(q_raw)
        dq_raw = (dq_acc * scale) * (sig_q * (1.0 + q_raw * (1.0 - sig_q)))
        tl.store(
            dkq_base + l_offs[:, None] * stride_kq_l + (S + s_offs)[None, :],
            dq_raw,
            mask=ls_mask,
        )


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _ref_simple_attn(
    kq_blc: torch.Tensor, hz_blc: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # kq_blc: [B, L, 2*S], hz_blc: [B, L, 2*D]
    S = kq_blc.shape[-1] // 2
    D = hz_blc.shape[-1] // 2
    k, q = torch.split(kq_blc, [S, S], dim=-1)
    k = torch.nn.functional.silu(k)
    q = torch.nn.functional.silu(q)
    v, z = torch.split(hz_blc, [D, D], dim=-1)
    # global_state: [B, D, S] = v^T @ k
    global_state = torch.matmul(v.transpose(-1, -2), k)
    # attn_out: [B, L, D] = (q @ global_state^T) * S^-0.5
    attn_out = torch.matmul(q, global_state.transpose(-1, -2)) * (S**-0.5)
    y = attn_out * torch.nn.functional.silu(z)
    return y, global_state


@torch.library.custom_op("care_ops::simple_attn_fwd", mutates_args=())
def _simple_attn_fwd_op(
    kq_blc: torch.Tensor,
    hz_blc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L, two_s = kq_blc.shape
    S = two_s // 2
    D = hz_blc.shape[-1] // 2

    if not (HAS_TRITON and kq_blc.is_cuda and kq_blc.dtype != torch.float64 and S <= 128):
        return _ref_simple_attn(kq_blc, hz_blc)

    kq_c = kq_blc.contiguous()
    hz_c = hz_blc.contiguous()
    y = torch.empty((B, L, D), device=kq_c.device, dtype=kq_c.dtype)
    state = torch.empty((B, D, S), device=kq_c.device, dtype=kq_c.dtype)

    block_s = max(16, _next_pow2(S))
    is_fp32 = kq_c.dtype == torch.float32
    use_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    block_d = 32 if (is_fp32 and block_s >= 64) else (64 if D >= 64 else max(16, _next_pow2(D)))
    block_l = 16 if L <= 16 else (32 if (block_s >= 64 or L < 64) else 64)
    scale = 1.0 / math.sqrt(float(S))

    grid = (B, triton.cdiv(D, block_d))
    _simple_attn_fwd_kernel[grid](
        kq_c,
        hz_c,
        y,
        state,
        B,
        L,
        D,
        S,
        scale,
        kq_c.stride(0),
        kq_c.stride(1),
        hz_c.stride(0),
        hz_c.stride(1),
        y.stride(0),
        y.stride(1),
        state.stride(0),
        state.stride(1),
        IS_FP32=is_fp32,
        USE_TF32=use_tf32,
        BLOCK_D=block_d,
        BLOCK_S=block_s,
        BLOCK_L=block_l,
        num_warps=4,
        num_stages=2,
    )
    return y, state


@_simple_attn_fwd_op.register_fake
def _simple_attn_fwd_fake(
    kq_blc: torch.Tensor,
    hz_blc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L, two_s = kq_blc.shape
    S = two_s // 2
    D = hz_blc.shape[-1] // 2
    return (
        torch.empty((B, L, D), device=kq_blc.device, dtype=kq_blc.dtype),
        torch.empty((B, D, S), device=kq_blc.device, dtype=kq_blc.dtype),
    )


@torch.library.custom_op("care_ops::simple_attn_bwd", mutates_args=())
def _simple_attn_bwd_op(
    dy_blc: torch.Tensor,
    dstate_ext: torch.Tensor | None,
    kq_blc: torch.Tensor,
    hz_blc: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L, two_s = kq_blc.shape
    S = two_s // 2
    D = hz_blc.shape[-1] // 2

    kq_c = kq_blc.contiguous()
    hz_c = hz_blc.contiguous()
    dy_c = dy_blc.contiguous()
    st_c = state.contiguous()
    has_dstate = dstate_ext is not None
    dst_ext_c = dstate_ext.contiguous() if has_dstate else st_c

    dhz = torch.empty_like(hz_c)
    dkq = torch.empty_like(kq_c)
    dstate_tot = torch.empty((B, D, S), device=kq_c.device, dtype=torch.float32)

    block_s = max(16, _next_pow2(S))
    is_fp32 = kq_c.dtype == torch.float32
    use_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    block_d = 32 if (is_fp32 and block_s >= 64) else (64 if D >= 64 else max(16, _next_pow2(D)))
    block_l = 16 if L <= 16 else (32 if (block_s >= 64 or L < 64) else 64)
    scale = 1.0 / math.sqrt(float(S))

    _simple_attn_bwd_hz_kernel[(B, triton.cdiv(D, block_d))](
        dy_c,
        dst_ext_c,
        kq_c,
        hz_c,
        st_c,
        dhz,
        dstate_tot,
        B,
        L,
        D,
        S,
        scale,
        kq_c.stride(0),
        kq_c.stride(1),
        hz_c.stride(0),
        hz_c.stride(1),
        dy_c.stride(0),
        dy_c.stride(1),
        st_c.stride(0),
        st_c.stride(1),
        HAS_DSTATE=has_dstate,
        IS_FP32=is_fp32,
        USE_TF32=use_tf32,
        BLOCK_D=block_d,
        BLOCK_S=block_s,
        BLOCK_L=block_l,
        num_warps=4,
        num_stages=2,
    )

    _simple_attn_bwd_kq_kernel[(B, triton.cdiv(L, block_l))](
        dy_c,
        kq_c,
        hz_c,
        st_c,
        dstate_tot,
        dkq,
        B,
        L,
        D,
        S,
        scale,
        kq_c.stride(0),
        kq_c.stride(1),
        hz_c.stride(0),
        hz_c.stride(1),
        dy_c.stride(0),
        dy_c.stride(1),
        st_c.stride(0),
        st_c.stride(1),
        IS_FP32=is_fp32,
        USE_TF32=use_tf32,
        BLOCK_D=block_d,
        BLOCK_S=block_s,
        BLOCK_L=block_l,
        num_warps=4,
        num_stages=2,
    )
    return dkq, dhz


@_simple_attn_bwd_op.register_fake
def _simple_attn_bwd_fake(
    dy_blc: torch.Tensor,
    dstate_ext: torch.Tensor | None,
    kq_blc: torch.Tensor,
    hz_blc: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(kq_blc), torch.empty_like(hz_blc)


def _attn_setup(ctx, inputs, output):
    kq_blc, hz_blc = inputs
    _y, state = output
    ctx.save_for_backward(kq_blc, hz_blc, state)


def _attn_bwd(ctx, grad_y, grad_state):
    kq_blc, hz_blc, state = ctx.saved_tensors
    if not (HAS_TRITON and kq_blc.is_cuda and kq_blc.dtype != torch.float64 and (kq_blc.shape[-1] // 2) <= 128):
        with torch.enable_grad():
            kq_r = kq_blc.detach().requires_grad_(True)
            hz_r = hz_blc.detach().requires_grad_(True)
            y_r, st_r = _ref_simple_attn(kq_r, hz_r)
            tensors = [y_r]
            grads = [grad_y]
            if grad_state is not None:
                tensors.append(st_r)
                grads.append(grad_state)
            dkq, dhz = torch.autograd.grad(tensors, (kq_r, hz_r), grads)
        return dkq, dhz
    return _simple_attn_bwd_op(grad_y, grad_state, kq_blc, hz_blc, state)


_simple_attn_fwd_op.register_autograd(_attn_bwd, setup_context=_attn_setup)


def simple_attention_fused(
    kq_blc: torch.Tensor,
    hz_blc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused SimpleAttention core operating on contiguous (B, L, 2*S) and (B, L, 2*D)."""
    return _simple_attn_fwd_op(kq_blc, hz_blc)
