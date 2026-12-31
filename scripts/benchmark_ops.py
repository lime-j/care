#!/usr/bin/env python3
"""Microbenchmarks and end-to-end training benchmarks for CaReNet fused operators."""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TRAINING))

import timm
from timm.data.random_erasing import RandomErasing
from timm.utils import ModelEmaV2

from care.ops import (
    FastModelEmaV2,
    FusedRandomErasing,
    care_weight_fused,
    channel_layernorm_fused,
    depthwise_conv3x3_nhwc_fused,
    fused_bn2d_relu,
    gated_residual_fused,
    optimize_carenet,
    simple_attention_fused,
)

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _time_cuda(fn, warmup=10, iters=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def benchmark_micro_ops():
    print("\n=== PER-OPERATOR MICROBENCHMARKS (RTX 4090, BF16 NHWC, bs=512) ===")
    print(f"{'Operator':44s} | {'PyTorch (ms)':>12s} | {'Triton (ms)':>11s} | {'Speedup':>8s}")
    print("-" * 84)

    # 1. CaReWeight (sum of typical M1 weight shapes: 128->512 1x1, 320->1280 1x1)
    p1 = torch.randn(1280, 320, 1, 1, device="cuda", requires_grad=True)
    p2 = torch.randn(1280, 320, 1, 1, device="cuda", requires_grad=True)
    p3 = torch.randn(1280, 320, 1, 1, device="cuda", requires_grad=True)
    buf = torch.zeros_like(p3)
    gw = torch.randn(1280, 320, 1, 1, device="cuda", dtype=torch.bfloat16)

    def ref_cw():
        p1.grad = p2.grad = p3.grad = None
        w = p3 + p1 * F.softplus(p2)
        buf.copy_(w.detach())
        w.to(torch.bfloat16).backward(gw)

    def fast_cw():
        p1.grad = p2.grad = p3.grad = None
        w = care_weight_fused(p1, p2, p3, weight_buf=buf, out_dtype=torch.bfloat16)
        w.backward(gw)

    t_ref, t_fast = _time_cuda(ref_cw), _time_cuda(fast_cw)
    print(f"{'CaReWeight (1280x320x1x1 fwd+bwd+buf)':44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")

    # 2. ChannelLayerNorm (Stage 0: 512x128x14x14 NHWC)
    x = torch.randn(512, 128, 14, 14, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).detach().requires_grad_(True)
    w = torch.ones(1, 128, 1, 1, device="cuda", requires_grad=True)
    b = torch.zeros(1, 128, 1, 1, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)

    def ref_ln():
        x.grad = w.grad = b.grad = None
        xf = x.float()
        mean = xf.mean(dim=1, keepdim=True)
        var = xf.var(dim=1, keepdim=True, unbiased=False)
        y = ((xf - mean) / torch.sqrt(var + 1e-5) * w + b).to(torch.bfloat16)
        y.backward(dy)

    def fast_ln():
        x.grad = w.grad = b.grad = None
        y = channel_layernorm_fused(x, w, b, 1e-5)
        y.backward(dy)

    t_ref, t_fast = _time_cuda(ref_ln), _time_cuda(fast_ln)
    print(f"{'ChannelLayerNorm (512x128x14x14 fwd+bwd)':44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")

    # 3. GatedResidual (Stage 0: 512x128x14x14 NHWC)
    y_in = torch.randn_like(x).detach().requires_grad_(True)
    alpha = torch.zeros(128, device="cuda", requires_grad=True)

    def ref_gr():
        x.grad = y_in.grad = alpha.grad = None
        a = torch.sigmoid(alpha).view(1, -1, 1, 1)
        out = ((1.0 - a) * x.float() + a * y_in.float()).to(torch.bfloat16)
        out.backward(dy)

    def fast_gr():
        x.grad = y_in.grad = alpha.grad = None
        out = gated_residual_fused(x, y_in, alpha)
        out.backward(dy)

    t_ref, t_fast = _time_cuda(ref_gr), _time_cuda(fast_gr)
    print(f"{'GatedResidual (512x128x14x14 fwd+bwd)':44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")

    # 4. SimpleAttention Core (Stage 0: B=512, L=196, D=128, S=64)
    kq = torch.randn(512, 196, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hz = torch.randn(512, 196, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy_a = torch.randn(512, 196, 128, device="cuda", dtype=torch.bfloat16)

    def ref_attn():
        kq.grad = hz.grad = None
        k, q = torch.split(kq, [64, 64], dim=-1)
        k, q = F.silu(k), F.silu(q)
        v, z = torch.split(hz, [128, 128], dim=-1)
        st = torch.matmul(v.transpose(-1, -2), k)
        out = torch.matmul(q, st.transpose(-1, -2)) * (64**-0.5) * F.silu(z)
        out.backward(dy_a)

    def fast_attn():
        kq.grad = hz.grad = None
        out, _st = simple_attention_fused(kq, hz)
        out.backward(dy_a)

    t_ref, t_fast = _time_cuda(ref_attn), _time_cuda(fast_attn)
    print(f"{'SimpleAttentionCore (512x196 D=128 S=64)':44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")

    # 5. Fused BN + ReLU (Stem conv0: 512x16x112x112 & Stage 0 FFN: 512x512x14x14)
    for label, C, H in (("FusedBN+ReLU Stem (512x16x112x112)", 16, 112), ("FusedBN+ReLU FFN (512x512x14x14)", 512, 14)):
        xb = torch.randn(512, C, H, H, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last).detach().requires_grad_(True)
        dyb = torch.randn_like(xb)
        bn = nn.BatchNorm2d(C).cuda()

        def ref_bn():
            xb.grad = bn.weight.grad = bn.bias.grad = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y = F.relu(bn(xb))
            y.backward(dyb)

        def fast_bn():
            xb.grad = bn.weight.grad = bn.bias.grad = None
            y = fused_bn2d_relu(
                xb, bn.weight, bn.bias, bn.running_mean, bn.running_var,
                bn.num_batches_tracked, True, bn.momentum, bn.eps, apply_relu=True
            )
            y.backward(dyb)

        t_ref, t_fast = _time_cuda(ref_bn), _time_cuda(fast_bn)
        print(f"{label:44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")

    # 6. Depthwise 3x3 Conv (Stage 0: 512x128x14x14)
    wdw = torch.randn(128, 1, 3, 3, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def ref_dw():
        x.grad = wdw.grad = None
        F.conv2d(x, wdw, None, stride=1, padding=1, groups=128).backward(dy)

    def fast_dw():
        x.grad = wdw.grad = None
        depthwise_conv3x3_nhwc_fused(x, wdw, None).backward(dy)

    t_ref, t_fast = _time_cuda(ref_dw), _time_cuda(fast_dw)
    print(f"{'DWConv3x3 NHWC (512x128x14x14 fwd+bwd)':44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")

    # 7. FastModelEmaV2 vs timm ModelEmaV2
    m = timm.create_model("carenet_m1").cuda()
    ema_ref = ModelEmaV2(m, decay=0.9995)
    ema_fast = FastModelEmaV2(m, decay=0.9995)
    t_ref = _time_cuda(lambda: ema_ref.update(m), warmup=5, iters=30)
    t_fast = _time_cuda(lambda: ema_fast.update(m), warmup=5, iters=30)
    print(f"{'ModelEmaV2.update (CaReNet-M1 full state)':44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")

    # 8. FusedRandomErasing vs timm RandomErasing (bs=512, 224x224)
    img = torch.randn(512, 3, 224, 224, device="cuda", dtype=torch.float32)
    re_ref = RandomErasing(probability=0.25, mode="pixel", count=1)
    re_fast = FusedRandomErasing(probability=0.25, mode="pixel", count=1)
    t_ref = _time_cuda(lambda: re_ref(img), warmup=5, iters=30)
    t_fast = _time_cuda(lambda: re_fast(img), warmup=5, iters=30)
    print(f"{'RandomErasing (512x3x224x224 pixel mode)':44s} | {t_ref:12.3f} | {t_fast:11.3f} | {t_ref/t_fast:7.2f}x")


def benchmark_e2e():
    print("\n=== END-TO-END CARENET-M1 TRAINING BENCHMARK (RTX 4090, 224x224) ===")
    print(f"{'Configuration':52s} | {'ms/512':>7s} | {'img/s':>8s} | {'VRAM':>6s} | {'310ep':>6s}")
    print("-" * 92)

    total_imgs_310ep = 1_281_167 * 310

    def run_cfg(
        name,
        *,
        amp_bf16=True,
        channels_last=True,
        use_fast_ops=False,
        use_fused_bn_relu=False,
        use_triton_dwconv=False,
        use_gemm_1x1=True,
        fast_ema=False,
        fused_adamw=False,
        compile_mode=None,
        bs=512,
        grad_accum=1,
        mesa=False,
    ):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = timm.create_model("carenet_m1").cuda()
        if use_fast_ops:
            optimize_carenet(
                model,
                use_gemm_1x1=use_gemm_1x1,
                use_fused_bn_relu=use_fused_bn_relu,
                use_triton_dwconv=use_triton_dwconv,
            )
        if channels_last:
            model = model.to(memory_format=torch.channels_last)

        ema = FastModelEmaV2(model, decay=0.9995) if fast_ema else ModelEmaV2(model, decay=0.9995)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=2.5e-3,
            weight_decay=0.05,
            fused=fused_adamw,
            capturable=(compile_mode == "cudagraph" and fused_adamw),
        )

        run_model = model
        run_ema = ema.module

        x = torch.randn(bs, 3, 224, 224, device="cuda")
        if channels_last:
            x = x.to(memory_format=torch.channels_last)
        y = torch.randint(0, 1000, (bs,), device="cuda")
        loss_fn = nn.CrossEntropyLoss()

        def _fwd_bwd_micro(zero_first: bool, do_step: bool):
            if zero_first:
                opt.zero_grad(set_to_none=False)
            if amp_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = run_model(x)
                    loss = loss_fn(out, y)
                    if mesa:
                        with torch.no_grad():
                            eo = run_ema(x)
                        loss = loss + (-(torch.softmax(eo.float(), -1) * torch.log_softmax(out.float(), -1)).sum(-1).mean())
            else:
                out = run_model(x)
                loss = loss_fn(out, y)
                if mesa:
                    with torch.no_grad():
                        eo = run_ema(x)
                    loss = loss + (-(torch.softmax(eo, -1) * torch.log_softmax(out, -1)).sum(-1).mean())
            (loss / grad_accum).backward()
            if do_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.02)
                opt.step()
                ema.update(model)

        if compile_mode == "cudagraph":
            # Warmup on side stream (initializes optimizer states, EMA cache, cuDNN & Triton)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    for k in range(grad_accum):
                        _fwd_bwd_micro(zero_first=(k == 0), do_step=(k == grad_accum - 1))
            torch.cuda.current_stream().wait_stream(s)

            g_accum = None
            if grad_accum > 1:
                g_first = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_first):
                    _fwd_bwd_micro(zero_first=True, do_step=False)
                if grad_accum > 2:
                    g_accum = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_accum):
                        _fwd_bwd_micro(zero_first=False, do_step=False)
                g_last = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_last):
                    _fwd_bwd_micro(zero_first=False, do_step=True)

                def train_step():
                    g_first.replay()
                    for _ in range(grad_accum - 2):
                        g_accum.replay()
                    g_last.replay()
            else:
                g_single = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_single):
                    _fwd_bwd_micro(zero_first=True, do_step=True)

                def train_step():
                    g_single.replay()
        else:
            def train_step():
                for k in range(grad_accum):
                    _fwd_bwd_micro(zero_first=(k == 0), do_step=(k == grad_accum - 1))

            for _ in range(5):
                train_step()

        torch.cuda.synchronize()
        iters = 30 if grad_accum == 1 else 10
        t0 = time.perf_counter()
        for _ in range(iters):
            train_step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        imgs_per_step = bs * grad_accum
        ips = imgs_per_step / dt
        ms_per_512 = (512.0 / ips) * 1000.0
        vram = torch.cuda.max_memory_allocated() / 1e9
        hrs_310 = (total_imgs_310ep / ips) / 3600.0
        print(f"{name:52s} | {ms_per_512:7.2f} | {ips:8.1f} | {vram:5.2f}G | {hrs_310:5.1f}h")

    run_cfg("1. Baseline FP32 NCHW", amp_bf16=False, channels_last=False)
    run_cfg("2. Baseline BF16 NHWC (eager)", amp_bf16=True, channels_last=True)
    run_cfg("3. + FastEMA + FusedAdamW (no custom ops)", fast_ema=True, fused_adamw=True)
    run_cfg("4. + Fused CaRe Ops (core, PyTorch BN)", use_fast_ops=True, use_fused_bn_relu=False, use_triton_dwconv=False, fast_ema=True, fused_adamw=True)
    run_cfg("5. + Fused CaRe Ops (core + Fused BN+ReLU)", use_fast_ops=True, use_fused_bn_relu=True, use_triton_dwconv=False, fast_ema=True, fused_adamw=True)
    run_cfg("6. Fused CaRe Ops + CUDAGraph (PyTorch BN)", use_fast_ops=True, use_fused_bn_relu=False, use_triton_dwconv=False, fast_ema=True, fused_adamw=True, compile_mode="cudagraph")
    run_cfg("7. Fused CaRe Ops + CUDAGraph (+ Fused BN+ReLU)", use_fast_ops=True, use_fused_bn_relu=True, use_triton_dwconv=False, fast_ema=True, fused_adamw=True, compile_mode="cudagraph")
    run_cfg("8. Global BS=2048 (512x4) CoreOps+Graph (no MESA)", use_fast_ops=True, use_fused_bn_relu=False, use_triton_dwconv=False, fast_ema=True, fused_adamw=True, compile_mode="cudagraph", bs=512, grad_accum=4, mesa=False)
    run_cfg("9. Global BS=2048 (512x4) FusedBN+Graph (no MESA)", use_fast_ops=True, use_fused_bn_relu=True, use_triton_dwconv=False, fast_ema=True, fused_adamw=True, compile_mode="cudagraph", bs=512, grad_accum=4, mesa=False)
    run_cfg("10. Global BS=2048 (512x4) CoreOps+Graph (+ MESA)", use_fast_ops=True, use_fused_bn_relu=False, use_triton_dwconv=False, fast_ema=True, fused_adamw=True, compile_mode="cudagraph", bs=512, grad_accum=4, mesa=True)
    run_cfg("11. Global BS=2048 (512x4) FusedBN+Graph (+ MESA)", use_fast_ops=True, use_fused_bn_relu=True, use_triton_dwconv=False, fast_ema=True, fused_adamw=True, compile_mode="cudagraph", bs=512, grad_accum=4, mesa=True)
    run_cfg("12. Global BS=2048 (1024x2) FusedBN+Graph (+ MESA)", use_fast_ops=True, use_fused_bn_relu=True, use_triton_dwconv=False, fast_ema=True, fused_adamw=True, compile_mode="cudagraph", bs=1024, grad_accum=2, mesa=True)


if __name__ == "__main__":
    benchmark_micro_ops()
    benchmark_e2e()
