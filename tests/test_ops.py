"""Numerical parity tests for CaReNet fused Triton/CUDA operators."""

import copy
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "training"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from care import CaReNet, merge
from care.ops import (
    HAS_TRITON,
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

CUDA_TRITON = torch.cuda.is_available() and HAS_TRITON


@unittest.skipUnless(CUDA_TRITON, "Requires CUDA + Triton")
class TestCaReOps(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    def test_care_weight_fused_fp32_and_bf16(self):
        for out_dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
            with self.subTest(out_dtype=out_dtype):
                shape = (320, 128, 3, 3)
                p1_a = torch.randn(shape, device="cuda", requires_grad=True)
                p2_a = (torch.randn(shape, device="cuda") * 8.0).detach().requires_grad_(True)
                p3_a = torch.randn(shape, device="cuda", requires_grad=True)
                buf_a = torch.zeros(shape, device="cuda")

                p1_b = p1_a.detach().clone().requires_grad_(True)
                p2_b = p2_a.detach().clone().requires_grad_(True)
                p3_b = p3_a.detach().clone().requires_grad_(True)
                buf_b = torch.zeros(shape, device="cuda")

                w_ref = p3_a + p1_a * F.softplus(p2_a)
                buf_a.copy_(w_ref.detach())
                w_ref_cast = w_ref.to(out_dtype)

                w_fast = care_weight_fused(p1_b, p2_b, p3_b, weight_buf=buf_b, out_dtype=out_dtype)

                torch.testing.assert_close(w_fast, w_ref_cast, atol=atol, rtol=rtol)
                torch.testing.assert_close(buf_b, buf_a, atol=1e-5, rtol=1e-5)

                grad_out = torch.randn_like(w_ref_cast)
                w_ref_cast.backward(grad_out)
                w_fast.backward(grad_out)

                torch.testing.assert_close(p1_b.grad, p1_a.grad, atol=atol, rtol=rtol)
                torch.testing.assert_close(p2_b.grad, p2_a.grad, atol=atol, rtol=rtol)
                torch.testing.assert_close(p3_b.grad, p3_a.grad, atol=atol, rtol=rtol)

    def test_channel_layernorm_fused(self):
        for layout in ("nhwc", "nchw", "ncl"):
            for dtype, atol, rtol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2e-2, 2e-2)):
                with self.subTest(layout=layout, dtype=dtype):
                    if layout == "ncl":
                        x_ref = torch.randn(16, 192, 49, device="cuda", dtype=dtype, requires_grad=True)
                    else:
                        x_ref = torch.randn(16, 128, 14, 14, device="cuda", dtype=dtype)
                        if layout == "nhwc":
                            x_ref = x_ref.to(memory_format=torch.channels_last)
                        x_ref = x_ref.detach().requires_grad_(True)
                    C = x_ref.shape[1]
                    w_shape = (1, C, 1) if layout == "ncl" else (1, C, 1, 1)
                    w_ref = torch.randn(w_shape, device="cuda", dtype=torch.float32, requires_grad=True)
                    b_ref = torch.randn(w_shape, device="cuda", dtype=torch.float32, requires_grad=True)

                    x_fast = x_ref.detach().clone().requires_grad_(True)
                    w_fast = w_ref.detach().clone().requires_grad_(True)
                    b_fast = b_ref.detach().clone().requires_grad_(True)

                    mean = x_ref.float().mean(dim=1, keepdim=True)
                    var = x_ref.float().var(dim=1, keepdim=True, unbiased=False)
                    y_ref = ((x_ref.float() - mean) / torch.sqrt(var + 1e-5) * w_ref + b_ref).to(dtype)

                    y_fast = channel_layernorm_fused(x_fast, w_fast, b_fast, 1e-5)
                    torch.testing.assert_close(y_fast, y_ref, atol=atol, rtol=rtol)

                    dy = torch.randn_like(y_ref)
                    y_ref.backward(dy)
                    y_fast.backward(dy)
                    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=atol, rtol=rtol)
                    torch.testing.assert_close(w_fast.grad, w_ref.grad, atol=5e-2 if dtype == torch.bfloat16 else 1e-3, rtol=2e-2)
                    torch.testing.assert_close(b_fast.grad, b_ref.grad, atol=5e-2 if dtype == torch.bfloat16 else 1e-3, rtol=2e-2)

    def test_gated_residual_fused(self):
        for layout in ("nhwc", "nchw"):
            for dtype, atol, rtol in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 2e-2, 2e-2)):
                with self.subTest(layout=layout, dtype=dtype):
                    x_ref = torch.randn(16, 128, 14, 14, device="cuda", dtype=dtype)
                    y_ref = torch.randn(16, 128, 14, 14, device="cuda", dtype=dtype)
                    if layout == "nhwc":
                        x_ref = x_ref.to(memory_format=torch.channels_last)
                        y_ref = y_ref.to(memory_format=torch.channels_last)
                    x_ref = x_ref.detach().requires_grad_(True)
                    y_ref = y_ref.detach().requires_grad_(True)
                    a_ref = torch.randn(128, device="cuda", dtype=torch.float32, requires_grad=True)

                    x_fast = x_ref.detach().clone().requires_grad_(True)
                    y_fast = y_ref.detach().clone().requires_grad_(True)
                    a_fast = a_ref.detach().clone().requires_grad_(True)

                    sig = torch.sigmoid(a_ref).view(1, -1, 1, 1)
                    out_ref = ((1.0 - sig) * x_ref.float() + sig * y_ref.float()).to(dtype)
                    out_fast = gated_residual_fused(x_fast, y_fast, a_fast)
                    torch.testing.assert_close(out_fast, out_ref, atol=atol, rtol=rtol)

                    dout = torch.randn_like(out_ref)
                    out_ref.backward(dout)
                    out_fast.backward(dout)
                    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=atol, rtol=rtol)
                    torch.testing.assert_close(y_fast.grad, y_ref.grad, atol=atol, rtol=rtol)
                    torch.testing.assert_close(a_fast.grad, a_ref.grad, atol=5e-2 if dtype == torch.bfloat16 else 1e-3, rtol=2e-2)

    def test_simple_attention_fused(self):
        configs = [(8, 196, 128, 64), (8, 49, 192, 32), (8, 16, 320, 16), (4, 256, 224, 64)]
        for B, L, D, S in configs:
            for use_dstate in (False, True):
                for dtype, atol, rtol in ((torch.float32, 2e-4, 2e-4), (torch.bfloat16, 5e-2, 3e-2)):
                    with self.subTest(B=B, L=L, D=D, S=S, use_dstate=use_dstate, dtype=dtype):
                        kq_ref = (torch.randn(B, L, 2 * S, device="cuda", dtype=dtype) * 0.5).detach().requires_grad_(True)
                        hz_ref = (torch.randn(B, L, 2 * D, device="cuda", dtype=dtype) * 0.5).detach().requires_grad_(True)
                        kq_fast = kq_ref.detach().clone().requires_grad_(True)
                        hz_fast = hz_ref.detach().clone().requires_grad_(True)

                        k, q = torch.split(kq_ref.float(), [S, S], dim=-1)
                        v, z = torch.split(hz_ref.float(), [D, D], dim=-1)
                        st_ref = torch.matmul(v.transpose(-1, -2), F.silu(k))
                        y_ref = torch.matmul(F.silu(q), st_ref.transpose(-1, -2)) * (S**-0.5) * F.silu(z)
                        y_ref, st_ref = y_ref.to(dtype), st_ref.to(dtype)

                        y_fast, st_fast = simple_attention_fused(kq_fast, hz_fast)
                        torch.testing.assert_close(y_fast, y_ref, atol=atol, rtol=rtol)
                        torch.testing.assert_close(st_fast, st_ref, atol=atol, rtol=rtol)

                        dy = torch.randn_like(y_ref) * 0.1
                        if use_dstate:
                            dst = torch.randn_like(st_ref) * 0.1
                            (y_ref * dy).sum().add((st_ref * dst).sum()).backward()
                            (y_fast * dy).sum().add((st_fast * dst).sum()).backward()
                        else:
                            (y_ref * dy).sum().backward()
                            (y_fast * dy).sum().backward()

                        torch.testing.assert_close(kq_fast.grad, kq_ref.grad, atol=atol, rtol=rtol)
                        torch.testing.assert_close(hz_fast.grad, hz_ref.grad, atol=atol, rtol=rtol)

    def test_fused_bn2d_relu(self):
        for apply_relu in (True, False):
            for training in (True, False):
                for C, H in ((16, 28), (128, 14), (512, 7)):
                    with self.subTest(apply_relu=apply_relu, training=training, C=C, H=H):
                        x_ref = torch.randn(32, C, H, H, device="cuda").to(memory_format=torch.channels_last).detach().requires_grad_(True)
                        x_fast = x_ref.detach().clone().requires_grad_(True)
                        bn_ref = nn.BatchNorm2d(C).cuda()
                        nn.init.normal_(bn_ref.weight, 1.0, 0.2)
                        nn.init.normal_(bn_ref.bias, 0.0, 0.2)
                        nn.init.normal_(bn_ref.running_mean, 0.1, 0.2)
                        nn.init.uniform_(bn_ref.running_var, 0.5, 1.5)
                        bn_fast = copy.deepcopy(bn_ref)
                        bn_ref.train(training)
                        bn_fast.train(training)

                        y_ref = bn_ref(x_ref)
                        if apply_relu:
                            y_ref = F.relu(y_ref)

                        y_fast = fused_bn2d_relu(
                            x_fast,
                            bn_fast.weight,
                            bn_fast.bias,
                            bn_fast.running_mean,
                            bn_fast.running_var,
                            bn_fast.num_batches_tracked,
                            training,
                            bn_fast.momentum,
                            bn_fast.eps,
                            apply_relu=apply_relu,
                        )
                        torch.testing.assert_close(y_fast, y_ref, atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(bn_fast.running_mean, bn_ref.running_mean, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(bn_fast.running_var, bn_ref.running_var, atol=1e-4, rtol=1e-4)

                        dy = torch.randn_like(y_ref)
                        y_ref.backward(dy)
                        y_fast.backward(dy)
                        torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
                        torch.testing.assert_close(bn_fast.weight.grad, bn_ref.weight.grad, atol=1e-3, rtol=1e-3)
                        torch.testing.assert_close(bn_fast.bias.grad, bn_ref.bias.grad, atol=1e-3, rtol=1e-3)

    def test_fused_bn2d_ghost_bn_group_parity(self):
        for apply_relu in (True, False):
            for C, H in ((16, 28), (128, 14)):
                with self.subTest(apply_relu=apply_relu, C=C, H=H):
                    x_full = torch.randn(32, C, H, H, device="cuda").to(memory_format=torch.channels_last)
                    x0 = x_full[:16].detach().clone().requires_grad_(True)
                    x1 = x_full[16:].detach().clone().requires_grad_(True)
                    x_ghost = x_full.detach().clone().requires_grad_(True)

                    bn0 = nn.BatchNorm2d(C).cuda()
                    nn.init.normal_(bn0.weight, 1.0, 0.2)
                    nn.init.normal_(bn0.bias, 0.0, 0.2)
                    nn.init.normal_(bn0.running_mean, 0.1, 0.2)
                    nn.init.uniform_(bn0.running_var, 0.5, 1.5)
                    bn1 = copy.deepcopy(bn0)
                    bn_g = copy.deepcopy(bn0)

                    y0 = bn0(x0)
                    y1 = bn1(x1)
                    if apply_relu:
                        y0, y1 = F.relu(y0), F.relu(y1)
                    y_ref = torch.cat([y0, y1], dim=0)

                    y_fast = fused_bn2d_relu(
                        x_ghost,
                        bn_g.weight,
                        bn_g.bias,
                        bn_g.running_mean,
                        bn_g.running_var,
                        bn_g.num_batches_tracked,
                        True,
                        bn_g.momentum,
                        bn_g.eps,
                        apply_relu=apply_relu,
                        bn_group_size=16,
                    )
                    torch.testing.assert_close(y_fast, y_ref, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(
                        bn_g.running_mean, 0.5 * (bn0.running_mean + bn1.running_mean), atol=1e-5, rtol=1e-5
                    )
                    torch.testing.assert_close(
                        bn_g.running_var, 0.5 * (bn0.running_var + bn1.running_var), atol=1e-4, rtol=1e-4
                    )

                    dy = torch.randn_like(y_ref)
                    y_ref.backward(dy)
                    y_fast.backward(dy)
                    torch.testing.assert_close(x_ghost.grad, torch.cat([x0.grad, x1.grad], dim=0), atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(bn_g.weight.grad, bn0.weight.grad + bn1.weight.grad, atol=2e-3, rtol=2e-3)
                    torch.testing.assert_close(bn_g.bias.grad, bn0.bias.grad + bn1.bias.grad, atol=2e-3, rtol=2e-3)

    def test_eval_bn_folding_parity(self):
        if str(TRAINING) not in sys.path:
            sys.path.insert(0, str(TRAINING))
        import timm

        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            ref = timm.create_model("carenet_m1").cuda()
            # Run one train forward to populate realistic BN running stats & CaReConv2d buffers
            x_warm = torch.randn(8, 3, 224, 224, device="cuda")
            with torch.no_grad():
                ref.train()
                _ = ref(x_warm)
            ref.eval()

            fast_fold = copy.deepcopy(ref)
            optimize_carenet(fast_fold, use_gemm_1x1=True, use_fused_bn_relu=True, fold_eval_bn=True)
            fast_fold = fast_fold.to(memory_format=torch.channels_last).eval()

            x = torch.randn(8, 3, 224, 224, device="cuda")
            x_cl = x.to(memory_format=torch.channels_last)
            with torch.no_grad():
                out_ref = ref(x)
                out_fold = fast_fold(x_cl)
                torch.testing.assert_close(out_fold, out_ref, atol=2e-4, rtol=2e-4)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_ref_bf = ref(x).float()
                    out_fold_bf = fast_fold(x_cl).float()
                torch.testing.assert_close(out_fold_bf, out_ref_bf, atol=8e-2, rtol=5e-2)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    def test_depthwise_conv3x3_nhwc_fused(self):
        for C, H in ((128, 14), (192, 7), (320, 4)):
            for has_bias in (False, True):
                with self.subTest(C=C, H=H, has_bias=has_bias):
                    x_ref = torch.randn(16, C, H, H, device="cuda").to(memory_format=torch.channels_last).detach().requires_grad_(True)
                    w_ref = torch.randn(C, 1, 3, 3, device="cuda", requires_grad=True)
                    b_ref = torch.randn(C, device="cuda", requires_grad=True) if has_bias else None

                    x_fast = x_ref.detach().clone().requires_grad_(True)
                    w_fast = w_ref.detach().clone().requires_grad_(True)
                    b_fast = b_ref.detach().clone().requires_grad_(True) if has_bias else None

                    y_ref = F.conv2d(x_ref, w_ref, b_ref, stride=1, padding=1, groups=C)
                    y_fast = depthwise_conv3x3_nhwc_fused(x_fast, w_fast, b_fast)
                    torch.testing.assert_close(y_fast, y_ref, atol=1e-4, rtol=1e-4)

                    dy = torch.randn_like(y_ref)
                    y_ref.backward(dy)
                    y_fast.backward(dy)
                    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(w_fast.grad, w_ref.grad, atol=1e-3, rtol=1e-3)
                    if has_bias:
                        torch.testing.assert_close(b_fast.grad, b_ref.grad, atol=1e-3, rtol=1e-3)

    def test_full_carenet_m1_parity_and_ema(self):
        if str(TRAINING) not in sys.path:
            sys.path.insert(0, str(TRAINING))
        import timm
        from timm.utils import ModelEmaV2

        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # Match convolution layout when testing backward. On Hopper, even
            # two unfused PyTorch models can take different ReLU branches near
            # zero when one uses NCHW and the other uses channels_last.
            nchw_ref = timm.create_model("carenet_m1").cuda()
            ref = copy.deepcopy(nchw_ref).to(memory_format=torch.channels_last)
            fast = copy.deepcopy(ref)
            optimize_carenet(fast, use_gemm_1x1=True, use_fused_bn_relu=True, use_triton_dwconv=True)
            fast = fast.to(memory_format=torch.channels_last)

            self.assertEqual(list(ref.state_dict().keys()), list(fast.state_dict().keys()))

            ema_ref = ModelEmaV2(ref, decay=0.9995)
            ema_fast = FastModelEmaV2(fast, decay=0.9995)

            x = torch.randn(8, 3, 224, 224, device="cuda")
            x_cl = x.to(memory_format=torch.channels_last)
            y = torch.randint(0, 1000, (8,), device="cuda")

            with torch.no_grad():
                out_nchw = nchw_ref(x)
            out_ref = ref(x_cl)
            out_fast = fast(x_cl)
            torch.testing.assert_close(out_fast, out_nchw, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(out_fast, out_ref, atol=1e-4, rtol=1e-4)

            F.cross_entropy(out_ref, y).backward()
            F.cross_entropy(out_fast, y).backward()
            for (n1, p1), (n2, p2) in zip(ref.named_parameters(), fast.named_parameters()):
                self.assertEqual(n1, n2)
                torch.testing.assert_close(p2.grad, p1.grad, atol=2e-3, rtol=5e-2)

            # Verify shadow weight buffers and EMA parity
            for (k1, v1), (k2, v2) in zip(ref.state_dict().items(), fast.state_dict().items()):
                self.assertEqual(k1, k2)
                if v1.is_floating_point():
                    torch.testing.assert_close(v2, v1, atol=1e-4, rtol=1e-4)

            with torch.no_grad():
                for p_r, p_f in zip(ref.parameters(), fast.parameters()):
                    delta = torch.randn_like(p_r) * 0.01
                    p_r.add_(delta)
                    p_f.add_(delta)
            ema_ref.update(ref)
            ema_fast.update(fast)
            for (k1, v1), (k2, v2) in zip(ema_ref.module.state_dict().items(), ema_fast.module.state_dict().items()):
                self.assertEqual(k1, k2)
                if v1.is_floating_point():
                    torch.testing.assert_close(v2, v1, atol=1e-4, rtol=1e-4)
                else:
                    torch.testing.assert_close(v2, v1, atol=0, rtol=0)

            # Also test care.CaReNet + merge compatibility
            pkg_ref = CaReNet("m1").cuda().eval()
            pkg_fast = optimize_carenet(copy.deepcopy(pkg_ref)).to(memory_format=torch.channels_last).eval()
            with torch.no_grad():
                torch.testing.assert_close(pkg_fast(x_cl), pkg_ref(x), atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(merge(pkg_fast)(x_cl), merge(pkg_ref)(x), atol=1e-4, rtol=1e-4)
        finally:
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    def test_fused_random_erasing(self):
        re = FusedRandomErasing(probability=0.5, mode="pixel", count=1)
        x = torch.zeros(64, 3, 224, 224, device="cuda").to(memory_format=torch.channels_last)
        out = re(x)
        changed = (out.abs().sum(dim=(1, 2, 3)) > 0).sum().item()
        self.assertGreater(changed, 10)
        self.assertLess(changed, 55)

    def test_cuda_graph_compat(self):
        if str(TRAINING) not in sys.path:
            sys.path.insert(0, str(TRAINING))
        import timm

        model = timm.create_model("carenet_m1").cuda()
        optimize_carenet(model, use_gemm_1x1=True, use_fused_bn_relu=True, use_triton_dwconv=False)
        model = model.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True, capturable=True)
        static_x = torch.randn(16, 3, 224, 224, device="cuda").to(memory_format=torch.channels_last)
        static_y = torch.randint(0, 1000, (16,), device="cuda")

        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(static_x), static_y)
                loss.backward()
                opt.step()
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        opt.zero_grad(set_to_none=False)
        with torch.cuda.graph(g, stream=s):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                static_out = model(static_x)
                static_loss = F.cross_entropy(static_out, static_y)
            static_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.02)
            opt.step()
        g.replay()
        torch.cuda.synchronize()
        self.assertEqual(tuple(static_out.shape), (16, 1000))
        self.assertTrue(torch.isfinite(static_loss).item())

    def test_gpu_augment_and_cosine_lr_parity(self):
        if str(TRAINING) not in sys.path:
            sys.path.insert(0, str(TRAINING))
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import yaml
        from types import SimpleNamespace
        from timm.scheduler import create_scheduler
        from care.ops.gpu_aug import GPUImageNetAugment
        from train_care_fast import cosine_lr_for_epoch

        # 1. Exact 310-epoch LR schedule parity with timm CosineLRScheduler
        cfg = yaml.safe_load((ROOT / "configs/imagenet.yaml").read_text())
        cfg["epochs"] = 300
        args = SimpleNamespace(**cfg)
        opt = torch.optim.AdamW([torch.zeros(1)], lr=args.lr)
        sched, total = create_scheduler(args, opt)
        self.assertEqual(total, 310)
        for ep in range(total):
            ref_lr = opt.param_groups[0]["lr"]
            fast_lr = cosine_lr_for_epoch(
                ep, args.lr, args.min_lr, args.warmup_lr, args.warmup_epochs, args.epochs
            )
            self.assertAlmostEqual(fast_lr, ref_lr, places=11, msg=f"LR mismatch at epoch {ep}")
            sched.step(ep + 1)

        # 2. GPUImageNetAugment finite outputs + exact Mixup/CutMix target normalization
        dev = torch.device("cuda")
        aug = GPUImageNetAugment(dev, chunk_size=16)
        cpu_imgs = torch.randint(0, 256, (32, 256, 256, 3), dtype=torch.uint8, pin_memory=True)
        cpu_lbls = torch.randint(0, 1000, (32,), dtype=torch.int64, pin_memory=True)
        dst_x = torch.empty((32, 3, 224, 224), device=dev, dtype=torch.bfloat16, memory_format=torch.channels_last)
        dst_t = torch.empty((32, 1000), device=dev, dtype=torch.float32)
        for _ in range(6):
            aug.augment_into(cpu_imgs, cpu_lbls, dst_x, dst_t, mixup_enabled=True)
            self.assertTrue(torch.isfinite(dst_x).all().item())
            self.assertTrue(dst_x.is_contiguous(memory_format=torch.channels_last))
            torch.testing.assert_close(dst_t.sum(dim=-1), torch.ones(32, device=dev), atol=1e-5, rtol=1e-5)

        # 3. GPUOfficialBatchAugment exact Triton uint8->BF16 normalize parity + Mixup/CutMix/RE
        from care.ops.gpu_aug import GPUOfficialBatchAugment, IMAGENET_MEAN, IMAGENET_STD

        u8_224 = torch.randint(0, 256, (32, 224, 224, 3), dtype=torch.uint8, pin_memory=True)
        aug_ref = GPUOfficialBatchAugment(dev, re_prob=0.0, mixup_alpha=0.0, cutmix_alpha=0.0)
        aug_ref.augment_into(u8_224, cpu_lbls, dst_x, dst_t, mixup_enabled=False)
        mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
        ref_x = ((u8_224.to(dev).permute(0, 3, 1, 2).float() / 255.0 - mean) / std).to(torch.bfloat16)
        torch.testing.assert_close(dst_x, ref_x, atol=2e-2, rtol=2e-2)

        aug_full = GPUOfficialBatchAugment(dev, re_prob=0.25, mixup_alpha=0.8, cutmix_alpha=1.0, mixup_group_size=16)
        for _ in range(6):
            aug_full.augment_into(u8_224, cpu_lbls, dst_x, dst_t, mixup_enabled=True)
            self.assertTrue(torch.isfinite(dst_x).all().item())
            self.assertTrue(dst_x.is_contiguous(memory_format=torch.channels_last))
            torch.testing.assert_close(dst_t.sum(dim=-1), torch.ones(32, device=dev), atol=1e-5, rtol=1e-5)

        # 4. Exact group-split Mixup parity (re_prob=0, mixup_switch_prob=0 -> pure Mixup in 2 groups of 16)
        aug_grp_a = GPUOfficialBatchAugment(
            dev, re_prob=0.0, mixup_alpha=0.8, cutmix_alpha=0.0, mixup_switch_prob=0.0, seed=777, mixup_group_size=16
        )
        dst_x_fp32 = torch.empty((32, 3, 224, 224), device=dev, dtype=torch.float32, memory_format=torch.channels_last)
        dst_t_a = torch.empty((32, 1000), device=dev, dtype=torch.float32)
        aug_grp_a.augment_into(u8_224, cpu_lbls, dst_x_fp32, dst_t_a, mixup_enabled=True)

        # Recompute exact reference for each 16-image group using identical RNG seed
        rng_ref = __import__("numpy").random.default_rng(777)
        ref_norm = (u8_224.to(dev).permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        ref_mix = torch.empty_like(ref_norm)
        for g in range(2):
            _ = float(rng_ref.random())
            lam_g = float(rng_ref.beta(0.8, 0.8))
            s0, s1 = g * 16, (g + 1) * 16
            ref_mix[s0:s1] = lam_g * ref_norm[s0:s1] + (1.0 - lam_g) * ref_norm[s0:s1].flip(0)
        torch.testing.assert_close(dst_x_fp32, ref_mix, atol=1e-4, rtol=1e-4)

    def test_gpu_official_batch_augment_async_no_meta_race(self):
        from care.ops.gpu_aug import GPUOfficialBatchAugment

        dev = torch.device("cuda")
        B = 64
        u8 = torch.randint(0, 256, (B, 224, 224, 3), device=dev, dtype=torch.uint8)
        lbl = torch.arange(B, device=dev, dtype=torch.int64)
        n_steps = 24  # > _meta_slots (16) to force ring-buffer wraparound under heavy async queueing!

        aug_ref = GPUOfficialBatchAugment(device=dev, img_size=224, re_prob=0.0, mixup_group_size=32, seed=777)
        ref_x, ref_t = [], []
        for _ in range(n_steps):
            dx = torch.empty((B, 3, 224, 224), device=dev, dtype=torch.float32, memory_format=torch.channels_last)
            dt = torch.empty((B, 1000), device=dev, dtype=torch.float32)
            aug_ref.augment_into(u8, lbl, dx, dt, mixup_enabled=True)
            torch.cuda.synchronize()
            ref_x.append(dx)
            ref_t.append(dt)

        aug_async = GPUOfficialBatchAugment(device=dev, img_size=224, re_prob=0.0, mixup_group_size=32, seed=777)
        aug_stream = torch.cuda.Stream(device=dev)
        comp_stream = torch.cuda.Stream(device=dev)
        a = torch.randn(2048, 2048, device=dev)
        b = torch.randn(2048, 2048, device=dev)
        ev = torch.cuda.Event()
        with torch.cuda.stream(comp_stream):
            for _ in range(6):
                _ = a @ b
            ev.record(comp_stream)

        async_x = [
            torch.empty((B, 3, 224, 224), device=dev, dtype=torch.float32, memory_format=torch.channels_last)
            for _ in range(n_steps)
        ]
        async_t = [torch.empty((B, 1000), device=dev, dtype=torch.float32) for _ in range(n_steps)]
        with torch.cuda.stream(aug_stream):
            aug_stream.wait_event(ev)
            for s in range(n_steps):
                aug_async.augment_into(u8, lbl, async_x[s], async_t[s], mixup_enabled=True)
        torch.cuda.synchronize()

        for s in range(n_steps):
            torch.testing.assert_close(async_t[s], ref_t[s], atol=1e-5, rtol=1e-5, msg=f"Target race at step {s}")
            torch.testing.assert_close(async_x[s], ref_x[s], atol=1e-4, rtol=1e-4, msg=f"Image race at step {s}")

    def test_fused_bn2d_ghost_bn_bf16_parity(self):
        for apply_relu in (True, False):
            for C, H in ((32, 28), (128, 14)):
                with self.subTest(apply_relu=apply_relu, C=C, H=H):
                    x_full = torch.randn(64, C, H, H, device="cuda", dtype=torch.bfloat16).to(
                        memory_format=torch.channels_last
                    )
                    x0 = x_full[:32].detach().clone().requires_grad_(True)
                    x1 = x_full[32:].detach().clone().requires_grad_(True)
                    x_ghost = x_full.detach().clone().requires_grad_(True)

                    bn0 = nn.BatchNorm2d(C).cuda()
                    nn.init.normal_(bn0.weight, 1.0, 0.2)
                    nn.init.normal_(bn0.bias, 0.0, 0.2)
                    nn.init.normal_(bn0.running_mean, 0.1, 0.2)
                    nn.init.uniform_(bn0.running_var, 0.5, 1.5)
                    bn1 = copy.deepcopy(bn0)
                    bn_g = copy.deepcopy(bn0)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        y0 = bn0(x0)
                        y1 = bn1(x1)
                        if apply_relu:
                            y0, y1 = F.relu(y0), F.relu(y1)
                        y_ref = torch.cat([y0, y1], dim=0)

                    y_fast = fused_bn2d_relu(
                        x_ghost,
                        bn_g.weight,
                        bn_g.bias,
                        bn_g.running_mean,
                        bn_g.running_var,
                        bn_g.num_batches_tracked,
                        True,
                        bn_g.momentum,
                        bn_g.eps,
                        apply_relu=apply_relu,
                        bn_group_size=32,
                    )
                    torch.testing.assert_close(y_fast.float(), y_ref.float(), atol=4e-2, rtol=2e-2)
                    torch.testing.assert_close(
                        bn_g.running_mean, 0.5 * (bn0.running_mean + bn1.running_mean), atol=1e-4, rtol=1e-4
                    )
                    torch.testing.assert_close(
                        bn_g.running_var, 0.5 * (bn0.running_var + bn1.running_var), atol=1e-3, rtol=1e-3
                    )

                    dy = torch.randn_like(y_ref)
                    y_ref.backward(dy)
                    y_fast.backward(dy)
                    torch.testing.assert_close(
                        x_ghost.grad.float(), torch.cat([x0.grad, x1.grad], dim=0).float(), atol=5e-2, rtol=3e-2
                    )
                    torch.testing.assert_close(bn_g.weight.grad, bn0.weight.grad + bn1.weight.grad, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(bn_g.bias.grad, bn0.bias.grad + bn1.bias.grad, atol=2e-2, rtol=2e-2)

    def test_care_weight_unaligned_slice(self):
        # Slice at a 4-byte-shifted offset (not 16-byte aligned) while remaining contiguous
        raw_a = torch.randn(3, 64 * 17 + 1, device="cuda")
        raw_b = raw_a.clone()
        p1_a = raw_a[0, 1:].view(64, 17, 1, 1).requires_grad_(True)
        p2_a = raw_a[1, 1:].view(64, 17, 1, 1).requires_grad_(True)
        p3_a = raw_a[2, 1:].view(64, 17, 1, 1).requires_grad_(True)
        p1_b = raw_b[0, 1:].view(64, 17, 1, 1).requires_grad_(True)
        p2_b = raw_b[1, 1:].view(64, 17, 1, 1).requires_grad_(True)
        p3_b = raw_b[2, 1:].view(64, 17, 1, 1).requires_grad_(True)
        self.assertNotEqual(p1_b.data_ptr() % 16, 0)

        w_ref = p3_a + p1_a * F.softplus(p2_a)
        w_fast = care_weight_fused(p1_b, p2_b, p3_b)
        torch.testing.assert_close(w_fast, w_ref, atol=1e-5, rtol=1e-5)

        gw = torch.randn_like(w_ref)
        w_ref.backward(gw)
        w_fast.backward(gw)
        torch.testing.assert_close(p1_b.grad, p1_a.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p2_b.grad, p2_a.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p3_b.grad, p3_a.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
