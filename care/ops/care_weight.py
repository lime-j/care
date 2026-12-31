"""Fused Triton forward and backward operators for CaReConv2d weight rectification.

Computes:
    W = p3 + p1 * softplus(p2)

in a single coalesced GPU memory pass preserving tensor memory layout (NCHW or
channels_last NHWC with zero transpose/copy overhead), optionally updating the
FP32 EMA shadow buffer in the same kernel launch, and computes (dp1, dp2, dp3)
in a single fused backward pass. Fully compatible with torch.compile and CUDA
Graphs (zero graph breaks, exact stride parity with fake kernels).
"""

from __future__ import annotations

import torch

from .care_weight_cuda import get_care_weight_cuda_ext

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
    def _care_weight_fwd_kernel(
        p1_ptr,
        p2_ptr,
        p3_ptr,
        out_ptr,
        buf_ptr,
        n_elements,
        WRITE_BUF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        p1 = tl.load(p1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        p2 = tl.load(p2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        p3 = tl.load(p3_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        abs_p2 = tl.abs(p2)
        sp = tl.where(
            p2 > 20.0,
            p2,
            tl.maximum(p2, 0.0) + tl.log(1.0 + tl.exp(-abs_p2)),
        )
        w = p3 + p1 * sp

        if WRITE_BUF:
            tl.store(buf_ptr + offsets, w, mask=mask)
        tl.store(out_ptr + offsets, w, mask=mask)

    @triton.jit
    def _care_weight_bwd_kernel(
        dw_ptr,
        p1_ptr,
        p2_ptr,
        dp1_ptr,
        dp2_ptr,
        dp3_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        dw = tl.load(dw_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        p1 = tl.load(p1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        p2 = tl.load(p2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        abs_p2 = tl.abs(p2)
        exp_neg = tl.exp(-abs_p2)
        sp = tl.where(
            p2 > 20.0,
            p2,
            tl.maximum(p2, 0.0) + tl.log(1.0 + exp_neg),
        )
        sig = tl.where(
            p2 > 20.0,
            1.0,
            tl.where(p2 >= 0.0, 1.0 / (1.0 + exp_neg), exp_neg / (1.0 + exp_neg)),
        )

        dp1 = dw * sp
        dp2 = dw * p1 * sig

        tl.store(dp1_ptr + offsets, dp1, mask=mask)
        tl.store(dp2_ptr + offsets, dp2, mask=mask)
        tl.store(dp3_ptr + offsets, dw, mask=mask)


def _dtype_from_code(code: int) -> torch.dtype:
    if code == 0:
        return torch.float32
    if code == 1:
        return torch.bfloat16
    if code == 2:
        return torch.float16
    if code == 3:
        return torch.float64
    raise ValueError(f"Unsupported dtype code: {code}")


def _code_from_dtype(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 0
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    if dtype == torch.float64:
        return 3
    raise ValueError(f"Unsupported dtype: {dtype}")


def _target_mem_format(ref: torch.Tensor) -> torch.memory_format:
    if ref.ndim == 4 and ref.is_contiguous(memory_format=torch.channels_last) and not ref.is_contiguous():
        return torch.channels_last
    return torch.contiguous_format


def _is_dense_same_layout(mem_fmt: torch.memory_format, *tensors: torch.Tensor) -> bool:
    """True iff all tensors are densely packed in the same memory format (ignoring size-1 dim strides)."""
    for t in tensors:
        if not t.is_contiguous(memory_format=mem_fmt):
            return False
    return True


def _match_layout(t: torch.Tensor, mem_fmt: torch.memory_format) -> torch.Tensor:
    return t if t.is_contiguous(memory_format=mem_fmt) else t.contiguous(memory_format=mem_fmt)


def _alloc_like(ref: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    dt = dtype if dtype is not None else ref.dtype
    mem_fmt = _target_mem_format(ref)
    return torch.empty(ref.shape, device=ref.device, dtype=dt, memory_format=mem_fmt)


def _all_aligned16(*tensors: torch.Tensor) -> bool:
    return all((t.data_ptr() & 15) == 0 for t in tensors)


@torch.library.custom_op("care_ops::care_weight_fwd", mutates_args=())
def _care_weight_fwd_op(
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = _dtype_from_code(out_dtype_code)
    if not (HAS_TRITON and p1.is_cuda and p1.dtype != torch.float64 and out_dtype != torch.float64):
        w = p3 + p1 * torch.nn.functional.softplus(p2)
        return w.to(out_dtype)

    mem_fmt = _target_mem_format(p3)
    out = _alloc_like(p3, out_dtype)
    p1_a = _match_layout(p1, mem_fmt)
    p2_a = _match_layout(p2, mem_fmt)
    p3_a = _match_layout(p3, mem_fmt)

    n = out.numel()
    ext = get_care_weight_cuda_ext() if p1_a.dtype == torch.float32 else None
    if ext is not None and _all_aligned16(p1_a, p2_a, p3_a, out):
        ext.launch_care_weight_fwd(p1_a, p2_a, p3_a, out, out, False)
        return out
    block = 1024 if n >= 4096 else 256
    _care_weight_fwd_kernel[(triton.cdiv(n, block),)](
        p1_a, p2_a, p3_a, out, out, n, WRITE_BUF=False, BLOCK_SIZE=block
    )
    return out


@_care_weight_fwd_op.register_fake
def _care_weight_fwd_fake(
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    out_dtype_code: int,
) -> torch.Tensor:
    return _alloc_like(p3, _dtype_from_code(out_dtype_code))


@torch.library.custom_op("care_ops::care_weight_fwd_dual", mutates_args=())
def _care_weight_fwd_dual_op(
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    out_dtype_code: int,
    buf_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure functional single-kernel op returning (w_compute, w_shadow) for torch.compile."""
    out_dtype = _dtype_from_code(out_dtype_code)
    buf_dtype = _dtype_from_code(buf_dtype_code)
    if not (HAS_TRITON and p1.is_cuda and p1.dtype != torch.float64 and out_dtype != torch.float64):
        w = p3 + p1 * torch.nn.functional.softplus(p2)
        return w.to(out_dtype), w.to(buf_dtype)

    mem_fmt = _target_mem_format(p3)
    out = _alloc_like(p3, out_dtype)
    buf = _alloc_like(p3, buf_dtype)
    p1_a = _match_layout(p1, mem_fmt)
    p2_a = _match_layout(p2, mem_fmt)
    p3_a = _match_layout(p3, mem_fmt)

    n = out.numel()
    ext = get_care_weight_cuda_ext() if (p1_a.dtype == torch.float32 and buf.dtype == torch.float32) else None
    if ext is not None and _all_aligned16(p1_a, p2_a, p3_a, out, buf):
        ext.launch_care_weight_fwd(p1_a, p2_a, p3_a, out, buf, True)
        return out, buf
    block = 1024 if n >= 4096 else 256
    _care_weight_fwd_kernel[(triton.cdiv(n, block),)](
        p1_a, p2_a, p3_a, out, buf, n, WRITE_BUF=True, BLOCK_SIZE=block
    )
    return out, buf


@_care_weight_fwd_dual_op.register_fake
def _care_weight_fwd_dual_fake(
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    out_dtype_code: int,
    buf_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _alloc_like(p3, _dtype_from_code(out_dtype_code)), _alloc_like(
        p3, _dtype_from_code(buf_dtype_code)
    )


@torch.library.custom_op("care_ops::care_weight_bwd", mutates_args=())
def _care_weight_bwd_op(
    grad_w: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (HAS_TRITON and grad_w.is_cuda and p1.dtype != torch.float64):
        sp = torch.nn.functional.softplus(p2)
        sig = torch.where(p2 > 20.0, torch.ones_like(p2), torch.sigmoid(p2))
        gw = grad_w.to(p1.dtype)
        return gw * sp, gw * p1 * sig, gw

    mem_fmt = _target_mem_format(p1)
    dp1 = _alloc_like(p1)
    dp2 = _alloc_like(p1)
    dp3 = _alloc_like(p1)
    gw_a = _match_layout(grad_w, mem_fmt)
    p1_a = _match_layout(p1, mem_fmt)
    p2_a = _match_layout(p2, mem_fmt)

    n = dp1.numel()
    ext = get_care_weight_cuda_ext() if p1_a.dtype == torch.float32 else None
    if ext is not None and _all_aligned16(gw_a, p1_a, p2_a, dp1, dp2, dp3):
        ext.launch_care_weight_bwd(gw_a, p1_a, p2_a, dp1, dp2, dp3)
        return dp1, dp2, dp3
    block = 1024 if n >= 4096 else 256
    _care_weight_bwd_kernel[(triton.cdiv(n, block),)](
        gw_a, p1_a, p2_a, dp1, dp2, dp3, n, BLOCK_SIZE=block
    )
    return dp1, dp2, dp3


@_care_weight_bwd_op.register_fake
def _care_weight_bwd_fake(
    grad_w: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _alloc_like(p1), _alloc_like(p1), _alloc_like(p1)


def _setup_context(ctx, inputs, output):
    p1, p2 = inputs[0], inputs[1]
    ctx.save_for_backward(p1, p2)


def _backward_pure(ctx, grad_out):
    p1, p2 = ctx.saved_tensors
    dp1, dp2, dp3 = _care_weight_bwd_op(grad_out, p1, p2)
    return dp1, dp2, dp3, None


def _backward_dual(ctx, grad_out, _grad_buf):
    p1, p2 = ctx.saved_tensors
    dp1, dp2, dp3 = _care_weight_bwd_op(grad_out, p1, p2)
    return dp1, dp2, dp3, None, None


_care_weight_fwd_op.register_autograd(_backward_pure, setup_context=_setup_context)
_care_weight_fwd_dual_op.register_autograd(_backward_dual, setup_context=_setup_context)


class _CaReWeightCachedFn(torch.autograd.Function):
    """Zero-copy eager path that writes weight_buf inside the same Triton kernel."""

    @staticmethod
    def forward(ctx, p1, p2, p3, weight_buf, out_dtype):
        ctx.save_for_backward(p1, p2)
        if not (
            HAS_TRITON
            and p1.is_cuda
            and p1.dtype != torch.float64
            and out_dtype != torch.float64
        ):
            w = p3 + p1 * torch.nn.functional.softplus(p2)
            weight_buf.copy_(w.detach())
            return w.to(out_dtype)

        mem_fmt = _target_mem_format(p3)
        out = _alloc_like(p3, out_dtype)
        p1_a = _match_layout(p1, mem_fmt)
        p2_a = _match_layout(p2, mem_fmt)
        p3_a = _match_layout(p3, mem_fmt)
        if _is_dense_same_layout(mem_fmt, p1_a, p2_a, p3_a, out, weight_buf):
            n = out.numel()
            ext = get_care_weight_cuda_ext() if (p1_a.dtype == torch.float32 and weight_buf.dtype == torch.float32) else None
            if ext is not None and _all_aligned16(p1_a, p2_a, p3_a, out, weight_buf):
                ext.launch_care_weight_fwd(p1_a, p2_a, p3_a, out, weight_buf, True)
                return out
            block = 1024 if n >= 4096 else 256
            _care_weight_fwd_kernel[(triton.cdiv(n, block),)](
                p1_a, p2_a, p3_a, out, weight_buf, n, WRITE_BUF=True, BLOCK_SIZE=block
            )
            return out

        w = p3 + p1 * torch.nn.functional.softplus(p2)
        weight_buf.copy_(w.detach())
        return w.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out):
        p1, p2 = ctx.saved_tensors
        if (
            p1.is_cuda
            and p1.dtype == torch.float32
            and not torch.compiler.is_compiling()
        ):
            ext = get_care_weight_cuda_ext()
            if ext is not None:
                mem_fmt = _target_mem_format(p1)
                dp1 = _alloc_like(p1)
                dp2 = _alloc_like(p1)
                dp3 = _alloc_like(p1)
                gw_a = _match_layout(grad_out, mem_fmt)
                p1_a = _match_layout(p1, mem_fmt)
                p2_a = _match_layout(p2, mem_fmt)
                if _all_aligned16(gw_a, p1_a, p2_a, dp1, dp2, dp3):
                    ext.launch_care_weight_bwd(gw_a, p1_a, p2_a, dp1, dp2, dp3)
                    return dp1, dp2, dp3, None, None
        dp1, dp2, dp3 = _care_weight_bwd_op(grad_out, p1, p2)
        return dp1, dp2, dp3, None, None


def care_weight_fused(
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    weight_buf: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute W = p3 + p1 * softplus(p2), optionally updating FP32 EMA shadow buffer."""
    dtype = out_dtype if out_dtype is not None else p3.dtype
    if weight_buf is None:
        return _care_weight_fwd_op(p1, p2, p3, _code_from_dtype(dtype))
    if torch.compiler.is_compiling():
        out, buf = _care_weight_fwd_dual_op(
            p1, p2, p3, _code_from_dtype(dtype), _code_from_dtype(weight_buf.dtype)
        )
        weight_buf.copy_(buf.detach())
        return out
    return _CaReWeightCachedFn.apply(p1, p2, p3, weight_buf, dtype)
