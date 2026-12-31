"""Native CUDA C++ float4-vectorized kernels for CaReConv2d weight rectification.

Because CaReNet invokes CaReWeight 36x in forward and 36x in backward on small
parameter tensors (4K-400K floats, <10 us GPU compute), a native C++/CUDA kernel
eliminates Triton's ~40 us Python wrapper launch latency while saturating memory
bandwidth via 128-bit float4 vector loads/stores. Falls back automatically to
Triton or PyTorch when nvcc/ninja is unavailable.
"""

from __future__ import annotations

import os
import threading

import torch

_EXT = None
_EXT_TRIED = False
_EXT_LOCK = threading.Lock()

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>

__device__ __forceinline__ float care_softplus(float x) {
    if (x > 20.0f) return x;
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

__device__ __forceinline__ void care_softplus_and_sig(float x, float& sp, float& sig) {
    if (x > 20.0f) {
        sp = x;
        sig = 1.0f;
        return;
    }
    float e = expf(-fabsf(x));
    sp = fmaxf(x, 0.0f) + log1pf(e);
    sig = (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

template <typename OutT, bool WriteBuf>
__global__ void care_weight_fwd_vec4_kernel(
    const float* __restrict__ p1,
    const float* __restrict__ p2,
    const float* __restrict__ p3,
    OutT* __restrict__ out,
    float* __restrict__ buf,
    int64_t n
) {
    int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = idx4 * 4;
    if (base + 3 < n) {
        float4 v1 = reinterpret_cast<const float4*>(p1)[idx4];
        float4 v2 = reinterpret_cast<const float4*>(p2)[idx4];
        float4 v3 = reinterpret_cast<const float4*>(p3)[idx4];

        float4 w;
        w.x = fmaf(v1.x, care_softplus(v2.x), v3.x);
        w.y = fmaf(v1.y, care_softplus(v2.y), v3.y);
        w.z = fmaf(v1.z, care_softplus(v2.z), v3.z);
        w.w = fmaf(v1.w, care_softplus(v2.w), v3.w);

        if constexpr (WriteBuf) {
            reinterpret_cast<float4*>(buf)[idx4] = w;
        }
        if constexpr (std::is_same<OutT, float>::value) {
            reinterpret_cast<float4*>(out)[idx4] = w;
        } else {
            out[base + 0] = static_cast<OutT>(w.x);
            out[base + 1] = static_cast<OutT>(w.y);
            out[base + 2] = static_cast<OutT>(w.z);
            out[base + 3] = static_cast<OutT>(w.w);
        }
    } else if (base < n) {
        for (int64_t i = base; i < n; ++i) {
            float w = fmaf(p1[i], care_softplus(p2[i]), p3[i]);
            if constexpr (WriteBuf) buf[i] = w;
            out[i] = static_cast<OutT>(w);
        }
    }
}

template <typename GwT>
__global__ void care_weight_bwd_vec4_kernel(
    const GwT* __restrict__ gw,
    const float* __restrict__ p1,
    const float* __restrict__ p2,
    float* __restrict__ dp1,
    float* __restrict__ dp2,
    float* __restrict__ dp3,
    int64_t n
) {
    int64_t idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = idx4 * 4;
    if (base + 3 < n) {
        float4 g;
        if constexpr (std::is_same<GwT, float>::value) {
            g = reinterpret_cast<const float4*>(gw)[idx4];
        } else {
            g.x = static_cast<float>(gw[base + 0]);
            g.y = static_cast<float>(gw[base + 1]);
            g.z = static_cast<float>(gw[base + 2]);
            g.w = static_cast<float>(gw[base + 3]);
        }
        float4 v1 = reinterpret_cast<const float4*>(p1)[idx4];
        float4 v2 = reinterpret_cast<const float4*>(p2)[idx4];

        float sp0, sg0, sp1, sg1, sp2, sg2, sp3, sg3;
        care_softplus_and_sig(v2.x, sp0, sg0);
        care_softplus_and_sig(v2.y, sp1, sg1);
        care_softplus_and_sig(v2.z, sp2, sg2);
        care_softplus_and_sig(v2.w, sp3, sg3);

        float4 o1{g.x * sp0, g.y * sp1, g.z * sp2, g.w * sp3};
        float4 o2{g.x * v1.x * sg0, g.y * v1.y * sg1, g.z * v1.z * sg2, g.w * v1.w * sg3};
        reinterpret_cast<float4*>(dp1)[idx4] = o1;
        reinterpret_cast<float4*>(dp2)[idx4] = o2;
        reinterpret_cast<float4*>(dp3)[idx4] = g;
    } else if (base < n) {
        for (int64_t i = base; i < n; ++i) {
            float g = static_cast<float>(gw[i]);
            float sp, sg;
            care_softplus_and_sig(p2[i], sp, sg);
            dp1[i] = g * sp;
            dp2[i] = g * p1[i] * sg;
            dp3[i] = g;
        }
    }
}

void launch_care_weight_fwd(
    torch::Tensor p1,
    torch::Tensor p2,
    torch::Tensor p3,
    torch::Tensor out,
    torch::Tensor buf,
    bool write_buf
) {
    int64_t n = out.numel();
    int threads = 256;
    int64_t blocks = ((n + 3) / 4 + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const float* p1_ptr = p1.data_ptr<float>();
    const float* p2_ptr = p2.data_ptr<float>();
    const float* p3_ptr = p3.data_ptr<float>();
    float* buf_ptr = write_buf ? buf.data_ptr<float>() : nullptr;

    if (out.scalar_type() == at::kFloat) {
        if (write_buf) {
            care_weight_fwd_vec4_kernel<float, true><<<blocks, threads, 0, stream>>>(
                p1_ptr, p2_ptr, p3_ptr, out.data_ptr<float>(), buf_ptr, n);
        } else {
            care_weight_fwd_vec4_kernel<float, false><<<blocks, threads, 0, stream>>>(
                p1_ptr, p2_ptr, p3_ptr, out.data_ptr<float>(), buf_ptr, n);
        }
    } else if (out.scalar_type() == at::kBFloat16) {
        if (write_buf) {
            care_weight_fwd_vec4_kernel<at::BFloat16, true><<<blocks, threads, 0, stream>>>(
                p1_ptr, p2_ptr, p3_ptr, out.data_ptr<at::BFloat16>(), buf_ptr, n);
        } else {
            care_weight_fwd_vec4_kernel<at::BFloat16, false><<<blocks, threads, 0, stream>>>(
                p1_ptr, p2_ptr, p3_ptr, out.data_ptr<at::BFloat16>(), buf_ptr, n);
        }
    } else if (out.scalar_type() == at::kHalf) {
        if (write_buf) {
            care_weight_fwd_vec4_kernel<at::Half, true><<<blocks, threads, 0, stream>>>(
                p1_ptr, p2_ptr, p3_ptr, out.data_ptr<at::Half>(), buf_ptr, n);
        } else {
            care_weight_fwd_vec4_kernel<at::Half, false><<<blocks, threads, 0, stream>>>(
                p1_ptr, p2_ptr, p3_ptr, out.data_ptr<at::Half>(), buf_ptr, n);
        }
    } else {
        TORCH_CHECK(false, "Unsupported out dtype for care_weight_fwd");
    }
}

void launch_care_weight_bwd(
    torch::Tensor gw,
    torch::Tensor p1,
    torch::Tensor p2,
    torch::Tensor dp1,
    torch::Tensor dp2,
    torch::Tensor dp3
) {
    int64_t n = p1.numel();
    int threads = 256;
    int64_t blocks = ((n + 3) / 4 + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const float* p1_ptr = p1.data_ptr<float>();
    const float* p2_ptr = p2.data_ptr<float>();
    float* dp1_ptr = dp1.data_ptr<float>();
    float* dp2_ptr = dp2.data_ptr<float>();
    float* dp3_ptr = dp3.data_ptr<float>();

    if (gw.scalar_type() == at::kFloat) {
        care_weight_bwd_vec4_kernel<float><<<blocks, threads, 0, stream>>>(
            gw.data_ptr<float>(), p1_ptr, p2_ptr, dp1_ptr, dp2_ptr, dp3_ptr, n);
    } else if (gw.scalar_type() == at::kBFloat16) {
        care_weight_bwd_vec4_kernel<at::BFloat16><<<blocks, threads, 0, stream>>>(
            gw.data_ptr<at::BFloat16>(), p1_ptr, p2_ptr, dp1_ptr, dp2_ptr, dp3_ptr, n);
    } else if (gw.scalar_type() == at::kHalf) {
        care_weight_bwd_vec4_kernel<at::Half><<<blocks, threads, 0, stream>>>(
            gw.data_ptr<at::Half>(), p1_ptr, p2_ptr, dp1_ptr, dp2_ptr, dp3_ptr, n);
    } else {
        TORCH_CHECK(false, "Unsupported grad_w dtype for care_weight_bwd");
    }
}
"""

_CPP_DECL = """
void launch_care_weight_fwd(torch::Tensor p1, torch::Tensor p2, torch::Tensor p3, torch::Tensor out, torch::Tensor buf, bool write_buf);
void launch_care_weight_bwd(torch::Tensor gw, torch::Tensor p1, torch::Tensor p2, torch::Tensor dp1, torch::Tensor dp2, torch::Tensor dp3);
"""


def get_care_weight_cuda_ext():
    global _EXT, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT
    with _EXT_LOCK:
        if _EXT_TRIED:
            return _EXT
        _EXT_TRIED = True
        if not torch.cuda.is_available() or os.environ.get("CARE_DISABLE_CUDA_EXT", "0") == "1":
            return None
        try:
            from torch.utils.cpp_extension import load_inline

            _EXT = load_inline(
                name="care_weight_cuda_ext_v2",
                cpp_sources=_CPP_DECL,
                cuda_sources=_CUDA_SRC,
                functions=["launch_care_weight_fwd", "launch_care_weight_bwd"],
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
        except Exception:
            _EXT = None
        return _EXT
