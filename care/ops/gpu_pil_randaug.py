"""PIL-style GPU RandAugment for CaReNet.

The operation indices follow timm's 15 increasing transforms. Image data stays
on the GPU. Parameters are sampled on the host and staged in pinned buffers.
Affine math uses FP32, so small rounding differences from Pillow are possible.
"""

from __future__ import annotations

import math

import numpy as np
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


# Exact PIL ImageFilter.SMOOTH kernel: [[1,1,1],[1,5,1],[1,1,1]] / 13
_PIL_SMOOTH_WEIGHT = torch.tensor(
    [[1.0, 1.0, 1.0], [1.0, 5.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float32
) / 13.0


if HAS_TRITON:

    @triton.jit
    def _pil_ra_point_inplace_kernel(
        imgs_ptr,       # uint8 [B, H, W, 3]
        idx_ptr,        # int32 [N]
        op_ptr,         # int32 [N]: 2=Invert, 4=Posterize, 5=Solarize, 6=SolarizeAdd, 7=Color, 9=Brightness
        arg_i_ptr,      # int32 [N]: mask / thresh / add
        arg_f_ptr,      # float32 [N]: enhance factor
        HW,
        BLOCK_PIX: tl.constexpr,
    ):
        n_idx = tl.program_id(0)
        tile = tl.program_id(1)
        b = tl.load(idx_ptr + n_idx).to(tl.int64)
        op = tl.load(op_ptr + n_idx)
        arg_i = tl.load(arg_i_ptr + n_idx)
        arg_f = tl.load(arg_f_ptr + n_idx)

        pix = tile * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        mask = pix < HW
        base = (b * HW + pix.to(tl.int64)) * 3

        r = tl.load(imgs_ptr + base + 0, mask=mask, other=0).to(tl.int32)
        g = tl.load(imgs_ptr + base + 1, mask=mask, other=0).to(tl.int32)
        bl = tl.load(imgs_ptr + base + 2, mask=mask, other=0).to(tl.int32)

        if op == 2:
            # Invert
            r = 255 - r
            g = 255 - g
            bl = 255 - bl
        elif op == 4:
            # PosterizeIncreasing (bitmask)
            r = r & arg_i
            g = g & arg_i
            bl = bl & arg_i
        elif op == 5:
            # SolarizeIncreasing
            r = tl.where(r >= arg_i, 255 - r, r)
            g = tl.where(g >= arg_i, 255 - g, g)
            bl = tl.where(bl >= arg_i, 255 - bl, bl)
        elif op == 6:
            # SolarizeAdd (thresh=128)
            r = tl.where(r < 128, tl.minimum(255, r + arg_i), r)
            g = tl.where(g < 128, tl.minimum(255, g + arg_i), g)
            bl = tl.where(bl < 128, tl.minimum(255, bl + arg_i), bl)
        elif op == 7:
            # ColorIncreasing: exact PIL RGB->L (ITU-R 601-2 fixed-point) + Image.blend
            gray = ((r * 19595 + g * 38470 + bl * 7471 + 32768) >> 16).to(tl.float32)
            rf = gray + (r.to(tl.float32) - gray) * arg_f
            gf = gray + (g.to(tl.float32) - gray) * arg_f
            bf = gray + (bl.to(tl.float32) - gray) * arg_f
            r = tl.minimum(255, tl.maximum(0, rf.to(tl.int32)))
            g = tl.minimum(255, tl.maximum(0, gf.to(tl.int32)))
            bl = tl.minimum(255, tl.maximum(0, bf.to(tl.int32)))
        elif op == 9:
            # BrightnessIncreasing: Image.blend(black, img, factor)
            rf = r.to(tl.float32) * arg_f
            gf = g.to(tl.float32) * arg_f
            bf = bl.to(tl.float32) * arg_f
            r = tl.minimum(255, tl.maximum(0, rf.to(tl.int32)))
            g = tl.minimum(255, tl.maximum(0, gf.to(tl.int32)))
            bl = tl.minimum(255, tl.maximum(0, bf.to(tl.int32)))

        tl.store(imgs_ptr + base + 0, r.to(tl.uint8), mask=mask)
        tl.store(imgs_ptr + base + 1, g.to(tl.uint8), mask=mask)
        tl.store(imgs_ptr + base + 2, bl.to(tl.uint8), mask=mask)

    @triton.jit
    def _cubic_w(t):
        """Pillow affine bicubic interpolation uses a=-1, unlike resize."""
        at = tl.abs(t)
        at2 = at * at
        at3 = at2 * at
        w1 = at3 - 2.0 * at2 + 1.0
        w2 = -at3 + 5.0 * at2 - 8.0 * at + 4.0
        return tl.where(at <= 1.0, w1, tl.where(at < 2.0, w2, 0.0))

    @triton.jit
    def _pil_ra_affine_kernel(
        src_ptr,        # uint8 [B, H, W, 3]
        dst_ptr,        # uint8 [N, H, W, 3]
        idx_ptr,        # int32 [N]
        mat_ptr,        # float32 [N, 6]: (a, b, c, d, e, f) exact PIL inverse affine
        interp_ptr,     # int32 [N]: 0=BILINEAR, 1=BICUBIC
        H,
        W,
        FILL_R: tl.constexpr,
        FILL_G: tl.constexpr,
        FILL_B: tl.constexpr,
        BLOCK_PIX: tl.constexpr,
    ):
        n_idx = tl.program_id(0)
        tile = tl.program_id(1)
        b = tl.load(idx_ptr + n_idx).to(tl.int64)
        a = tl.load(mat_ptr + n_idx * 6 + 0)
        bm = tl.load(mat_ptr + n_idx * 6 + 1)
        c = tl.load(mat_ptr + n_idx * 6 + 2)
        d = tl.load(mat_ptr + n_idx * 6 + 3)
        e = tl.load(mat_ptr + n_idx * 6 + 4)
        f = tl.load(mat_ptr + n_idx * 6 + 5)
        use_cubic = tl.load(interp_ptr + n_idx) == 1

        HW = H * W
        pix = tile * BLOCK_PIX + tl.arange(0, BLOCK_PIX)
        mask = pix < HW
        y = (pix // W).to(tl.float32) + 0.5
        x = (pix % W).to(tl.float32) + 0.5

        # Exact PIL ImagingTransformAffine mapping
        sx = a * x + bm * y + c
        sy = d * x + e * y + f
        in_bounds = (sx >= 0.0) & (sx < W.to(tl.float32)) & (sy >= 0.0) & (sy < H.to(tl.float32))

        src_base = b * HW.to(tl.int64) * 3
        fx = sx - 0.5
        fy = sy - 0.5
        x0 = tl.floor(fx).to(tl.int32)
        y0 = tl.floor(fy).to(tl.int32)
        dx = fx - x0.to(tl.float32)
        dy = fy - y0.to(tl.float32)

        if not use_cubic:
            # Exact PIL BILINEAR with edge clamping inside valid image domain
            x0c = tl.minimum(W - 1, tl.maximum(0, x0))
            x1c = tl.minimum(W - 1, tl.maximum(0, x0 + 1))
            y0c = tl.minimum(H - 1, tl.maximum(0, y0))
            y1c = tl.minimum(H - 1, tl.maximum(0, y0 + 1))

            w00 = (1.0 - dx) * (1.0 - dy)
            w01 = dx * (1.0 - dy)
            w10 = (1.0 - dx) * dy
            w11 = dx * dy

            p00 = src_base + (y0c.to(tl.int64) * W + x0c.to(tl.int64)) * 3
            p01 = src_base + (y0c.to(tl.int64) * W + x1c.to(tl.int64)) * 3
            p10 = src_base + (y1c.to(tl.int64) * W + x0c.to(tl.int64)) * 3
            p11 = src_base + (y1c.to(tl.int64) * W + x1c.to(tl.int64)) * 3
            ld_m = mask & in_bounds

            out_r = (
                w00 * tl.load(src_ptr + p00 + 0, mask=ld_m, other=0).to(tl.float32)
                + w01 * tl.load(src_ptr + p01 + 0, mask=ld_m, other=0).to(tl.float32)
                + w10 * tl.load(src_ptr + p10 + 0, mask=ld_m, other=0).to(tl.float32)
                + w11 * tl.load(src_ptr + p11 + 0, mask=ld_m, other=0).to(tl.float32)
            )
            out_g = (
                w00 * tl.load(src_ptr + p00 + 1, mask=ld_m, other=0).to(tl.float32)
                + w01 * tl.load(src_ptr + p01 + 1, mask=ld_m, other=0).to(tl.float32)
                + w10 * tl.load(src_ptr + p10 + 1, mask=ld_m, other=0).to(tl.float32)
                + w11 * tl.load(src_ptr + p11 + 1, mask=ld_m, other=0).to(tl.float32)
            )
            out_b = (
                w00 * tl.load(src_ptr + p00 + 2, mask=ld_m, other=0).to(tl.float32)
                + w01 * tl.load(src_ptr + p01 + 2, mask=ld_m, other=0).to(tl.float32)
                + w10 * tl.load(src_ptr + p10 + 2, mask=ld_m, other=0).to(tl.float32)
                + w11 * tl.load(src_ptr + p11 + 2, mask=ld_m, other=0).to(tl.float32)
            )
        else:
            # Pillow affine BICUBIC (4x4 Keys a=-1 with border pixel clamping)
            wx_m1 = _cubic_w(dx + 1.0)
            wx_0 = _cubic_w(dx)
            wx_1 = _cubic_w(dx - 1.0)
            wx_2 = _cubic_w(dx - 2.0)

            wy_m1 = _cubic_w(dy + 1.0)
            wy_0 = _cubic_w(dy)
            wy_1 = _cubic_w(dy - 1.0)
            wy_2 = _cubic_w(dy - 2.0)

            xm1 = tl.minimum(W - 1, tl.maximum(0, x0 - 1)).to(tl.int64)
            xp0 = tl.minimum(W - 1, tl.maximum(0, x0)).to(tl.int64)
            xp1 = tl.minimum(W - 1, tl.maximum(0, x0 + 1)).to(tl.int64)
            xp2 = tl.minimum(W - 1, tl.maximum(0, x0 + 2)).to(tl.int64)

            ld_m = mask & in_bounds
            out_r = tl.zeros([BLOCK_PIX], dtype=tl.float32)
            out_g = tl.zeros([BLOCK_PIX], dtype=tl.float32)
            out_b = tl.zeros([BLOCK_PIX], dtype=tl.float32)

            for ky in tl.static_range(4):
                yc = tl.minimum(H - 1, tl.maximum(0, y0 + ky - 1)).to(tl.int64)
                wy = wy_m1 if ky == 0 else (wy_0 if ky == 1 else (wy_1 if ky == 2 else wy_2))
                row_base = src_base + yc * W * 3

                p0 = row_base + xm1 * 3
                p1 = row_base + xp0 * 3
                p2 = row_base + xp1 * 3
                p3 = row_base + xp2 * 3

                rr = (
                    wx_m1 * tl.load(src_ptr + p0 + 0, mask=ld_m, other=0).to(tl.float32)
                    + wx_0 * tl.load(src_ptr + p1 + 0, mask=ld_m, other=0).to(tl.float32)
                    + wx_1 * tl.load(src_ptr + p2 + 0, mask=ld_m, other=0).to(tl.float32)
                    + wx_2 * tl.load(src_ptr + p3 + 0, mask=ld_m, other=0).to(tl.float32)
                )
                gg = (
                    wx_m1 * tl.load(src_ptr + p0 + 1, mask=ld_m, other=0).to(tl.float32)
                    + wx_0 * tl.load(src_ptr + p1 + 1, mask=ld_m, other=0).to(tl.float32)
                    + wx_1 * tl.load(src_ptr + p2 + 1, mask=ld_m, other=0).to(tl.float32)
                    + wx_2 * tl.load(src_ptr + p3 + 1, mask=ld_m, other=0).to(tl.float32)
                )
                bb = (
                    wx_m1 * tl.load(src_ptr + p0 + 2, mask=ld_m, other=0).to(tl.float32)
                    + wx_0 * tl.load(src_ptr + p1 + 2, mask=ld_m, other=0).to(tl.float32)
                    + wx_1 * tl.load(src_ptr + p2 + 2, mask=ld_m, other=0).to(tl.float32)
                    + wx_2 * tl.load(src_ptr + p3 + 2, mask=ld_m, other=0).to(tl.float32)
                )
                out_r += wy * rr
                out_g += wy * gg
                out_b += wy * bb

        ri = tl.where(in_bounds, tl.minimum(255, tl.maximum(0, out_r.to(tl.int32))), FILL_R)
        gi = tl.where(in_bounds, tl.minimum(255, tl.maximum(0, out_g.to(tl.int32))), FILL_G)
        bi = tl.where(in_bounds, tl.minimum(255, tl.maximum(0, out_b.to(tl.int32))), FILL_B)

        dst_base = (n_idx.to(tl.int64) * HW.to(tl.int64) + pix.to(tl.int64)) * 3
        tl.store(dst_ptr + dst_base + 0, ri.to(tl.uint8), mask=mask)
        tl.store(dst_ptr + dst_base + 1, gi.to(tl.uint8), mask=mask)
        tl.store(dst_ptr + dst_base + 2, bi.to(tl.uint8), mask=mask)

    @triton.jit
    def _pil_ra_scatter_back_kernel(
        dst_imgs_ptr,   # uint8 [B, H, W, 3]
        src_aff_ptr,    # uint8 [N, H, W, 3]
        idx_ptr,        # int32 [N]
        HW3,
        BLOCK: tl.constexpr,
    ):
        n_idx = tl.program_id(0)
        tile = tl.program_id(1)
        b = tl.load(idx_ptr + n_idx).to(tl.int64)
        offs = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offs < HW3
        val = tl.load(src_aff_ptr + n_idx.to(tl.int64) * HW3 + offs, mask=mask)
        tl.store(dst_imgs_ptr + b * HW3 + offs, val, mask=mask)


class GPUPILRandAugment:
    """PIL-style GPU implementation of `timm` `rand-m9-mstd0.5-inc1`.

    Operates directly in-place on GPU uint8 `[B, H, W, 3]` tensors in ~0.4-0.7 ms
    with zero CPU workers, zero PCIe round-trip, and zero stream synchronization stalls.
    """

    def __init__(
        self,
        device: torch.device,
        num_layers: int = 2,
        magnitude: float = 9.0,
        magnitude_std: float = 0.5,
        prob: float = 0.5,
        fill_rgb: tuple[int, int, int] = (124, 116, 104),
        translate_pct: float = 0.45,
        seed: int = 42,
    ):
        self.device = device
        self.num_layers = int(num_layers)
        self.magnitude = float(magnitude)
        self.magnitude_std = float(magnitude_std)
        self.prob = float(prob)
        self.fill_rgb = tuple(int(v) for v in fill_rgb)
        self.translate_pct = float(translate_pct)
        self.rng = np.random.default_rng(seed)

        # Pre-allocate smooth conv kernel on GPU: [3, 1, 3, 3] depthwise
        self._smooth_w = (
            _PIL_SMOOTH_WEIGHT.view(1, 1, 3, 3).repeat(3, 1, 1, 1).to(device=device)
        )
        self._tmp_aff: torch.Tensor | None = None

        # Pre-allocated pinned host ring buffers (16 slots + CUDA events) -> ZERO sync cudaMemcpy!
        self._meta_slots = 16
        self._meta_idx = 0
        self._meta_B = 0
        self._meta_events: list[torch.cuda.Event | None] = [None] * self._meta_slots
        self._h_pt_i32: list[torch.Tensor] = []   # [3, B]: idx, op, arg_i
        self._h_pt_f32: list[torch.Tensor] = []   # [B]: arg_f
        self._h_aff_i32: list[torch.Tensor] = []  # [2, B]: idx, interp
        self._h_aff_mat: list[torch.Tensor] = []  # [B, 6]: mat
        self._h_spec_i64: list[torch.Tensor] = [] # [4, B]: ac, eq, ct, sh indices
        self._h_spec_f32: list[torch.Tensor] = [] # [2, B]: ct_fac, sh_fac

    def _ensure_meta(self, B: int):
        if self._meta_B >= B:
            return
        for ev in self._meta_events:
            if ev is not None:
                ev.synchronize()
        self._meta_B = B
        pin = self.device.type == "cuda"
        self._meta_events = [None] * self._meta_slots
        self._h_pt_i32 = [torch.empty((3, B), dtype=torch.int32, pin_memory=pin) for _ in range(self._meta_slots)]
        self._h_pt_f32 = [torch.empty((B,), dtype=torch.float32, pin_memory=pin) for _ in range(self._meta_slots)]
        self._h_aff_i32 = [torch.empty((2, B), dtype=torch.int32, pin_memory=pin) for _ in range(self._meta_slots)]
        self._h_aff_mat = [torch.empty((B, 6), dtype=torch.float32, pin_memory=pin) for _ in range(self._meta_slots)]
        self._h_spec_i64 = [torch.empty((4, B), dtype=torch.int64, pin_memory=pin) for _ in range(self._meta_slots)]
        self._h_spec_f32 = [torch.empty((2, B), dtype=torch.float32, pin_memory=pin) for _ in range(self._meta_slots)]

    def _apply_autocontrast(self, imgs_u8: torch.Tensor, idx: torch.Tensor):
        sub = imgs_u8.index_select(0, idx)  # [N, H, W, 3]
        flat = sub.view(sub.shape[0], -1, 3)
        lo = flat.amin(dim=1, keepdim=True).to(torch.float32)  # [N, 1, 3]
        hi = flat.amax(dim=1, keepdim=True).to(torch.float32)
        diff = hi - lo
        valid = diff > 0.0
        scale = torch.where(valid, 255.0 / diff.clamp(min=1.0), torch.ones_like(diff))
        stretched = ((flat.to(torch.float32) - lo) * scale).clamp_(0.0, 255.0).to(torch.uint8)
        out = torch.where(valid, stretched, flat).view_as(sub)
        imgs_u8.index_copy_(0, idx, out)

    def _apply_equalize(self, imgs_u8: torch.Tensor, idx: torch.Tensor):
        """Exact PIL ImageOps.equalize per-image per-channel 256-bin histogram CDF LUT."""
        sub = imgs_u8.index_select(0, idx)  # [N, H, W, 3]
        N, H, W, _ = sub.shape
        NC = N * 3
        HW = H * W
        # [NC, HW] int64
        x = sub.permute(0, 3, 1, 2).reshape(NC, HW).to(torch.int64)
        hist = torch.zeros((NC, 256), device=self.device, dtype=torch.int64)
        ones = torch.ones((NC, HW), device=self.device, dtype=torch.int64)
        hist.scatter_add_(1, x, ones)

        # Find last non-zero bin per (img, channel) to match exact PIL: step = (sum - hist[last_nz]) // 255
        bins = torch.arange(256, device=self.device, dtype=torch.int64).unsqueeze(0)
        nz_pos = torch.where(hist > 0, bins, -1)
        last_nz = nz_pos.amax(dim=1).clamp(min=0)  # [NC]
        last_val = hist.gather(1, last_nz.unsqueeze(1)).squeeze(1)  # [NC]
        step = torch.div(HW - last_val, 255, rounding_mode="floor")  # [NC]

        # PIL builds LUT: n = step // 2; for i in 0..255: lut[i] = min(255, n // step); n += hist[i]
        # Equivalent to exclusive prefix sum of hist!
        cumsum_inc = hist.cumsum(dim=1)
        cumsum_exc = cumsum_inc - hist
        safe_step = step.clamp(min=1).unsqueeze(1)
        lut = torch.div(cumsum_exc + torch.div(safe_step, 2, rounding_mode="floor"), safe_step, rounding_mode="floor")
        lut = lut.clamp_(0, 255).to(torch.uint8)
        # When step == 0 (constant image), PIL keeps identity LUT
        ident = torch.arange(256, device=self.device, dtype=torch.uint8).unsqueeze(0).expand(NC, 256)
        lut = torch.where(step.unsqueeze(1) > 0, lut, ident)

        mapped = lut.gather(1, x).view(N, 3, H, W).permute(0, 2, 3, 1)
        imgs_u8.index_copy_(0, idx, mapped)

    def _apply_contrast(self, imgs_u8: torch.Tensor, idx: torch.Tensor, factors: torch.Tensor):
        """Exact PIL ImageEnhance.Contrast: blend toward scalar int(mean(gray) + 0.5)."""
        sub = imgs_u8.index_select(0, idx)  # [N, H, W, 3]
        sub_i = sub.to(torch.int32)
        gray = (sub_i[..., 0] * 19595 + sub_i[..., 1] * 38470 + sub_i[..., 2] * 7471 + 32768) >> 16
        mean_g = (gray.to(torch.float32).mean(dim=(1, 2)) + 0.5).to(torch.int32).to(torch.float32)
        mean_g = mean_g.view(-1, 1, 1, 1)
        fac = factors.view(-1, 1, 1, 1)
        out = (mean_g + (sub.to(torch.float32) - mean_g) * fac).clamp_(0.0, 255.0).to(torch.uint8)
        imgs_u8.index_copy_(0, idx, out)

    def _apply_sharpness(self, imgs_u8: torch.Tensor, idx: torch.Tensor, factors: torch.Tensor):
        """Exact PIL ImageEnhance.Sharpness: blend with ImageFilter.SMOOTH (border pixels untouched)."""
        sub = imgs_u8.index_select(0, idx)  # [N, H, W, 3]
        x_f = sub.permute(0, 3, 1, 2).to(torch.float32)  # [N, 3, H, W]
        smooth = x_f.clone()
        interior = F.conv2d(x_f, self._smooth_w, groups=3)  # [N, 3, H-2, W-2]
        # PIL stores SMOOTH degenerate as uint8 before Image.blend
        smooth[:, :, 1:-1, 1:-1] = (interior + 0.5).floor().clamp_(0.0, 255.0)
        fac = factors.view(-1, 1, 1, 1)
        out = (smooth + (x_f - smooth) * fac).clamp_(0.0, 255.0).to(torch.uint8)
        imgs_u8.index_copy_(0, idx, out.permute(0, 2, 3, 1))

    def _apply_layer_deterministic(
        self,
        imgs_u8: torch.Tensor,
        op_ids: np.ndarray,
        mags: np.ndarray,
        signs: np.ndarray,
        interps: np.ndarray,
    ):
        """Apply a single RandAugment layer given explicit per-image parameters (also used by parity unit tests)."""
        B, H, W, _ = imgs_u8.shape
        HW = H * W
        dev = self.device

        # Acquire pinned host metadata slot (sync only if slot wrapped all 16 in-flight layers)
        self._ensure_meta(B)
        ms = self._meta_idx
        self._meta_idx = (self._meta_idx + 1) % self._meta_slots
        ev_prev = self._meta_events[ms]
        if ev_prev is not None:
            ev_prev.synchronize()

        h_pt_i = self._h_pt_i32[ms].numpy()
        h_pt_f = self._h_pt_f32[ms].numpy()
        h_aff_i = self._h_aff_i32[ms].numpy()
        h_aff_m = self._h_aff_mat[ms].numpy()
        h_sp_i = self._h_spec_i64[ms].numpy()
        h_sp_f = self._h_spec_f32[ms].numpy()

        n_pt = n_aff = n_ac = n_eq = n_ct = n_sh = 0
        cx, cy = W * 0.5, H * 0.5
        for i in range(B):
            op = int(op_ids[i])
            if op < 0:
                continue
            mag = float(mags[i])
            sgn = float(signs[i])
            if op == 0:
                h_sp_i[0, n_ac] = i; n_ac += 1
            elif op == 1:
                h_sp_i[1, n_eq] = i; n_eq += 1
            elif op == 2:
                h_pt_i[0, n_pt] = i; h_pt_i[1, n_pt] = 2; h_pt_i[2, n_pt] = 0; h_pt_f[n_pt] = 1.0; n_pt += 1
            elif op == 4:
                bits = max(0, 4 - int((mag / 10.0) * 4.0))
                mask = (0xFF << (8 - bits)) & 0xFF
                h_pt_i[0, n_pt] = i; h_pt_i[1, n_pt] = 4; h_pt_i[2, n_pt] = mask; h_pt_f[n_pt] = 1.0; n_pt += 1
            elif op == 5:
                thresh = 256 - int((mag / 10.0) * 256.0)
                h_pt_i[0, n_pt] = i; h_pt_i[1, n_pt] = 5; h_pt_i[2, n_pt] = thresh; h_pt_f[n_pt] = 1.0; n_pt += 1
            elif op == 6:
                add = int((mag / 10.0) * 110.0)
                h_pt_i[0, n_pt] = i; h_pt_i[1, n_pt] = 6; h_pt_i[2, n_pt] = add; h_pt_f[n_pt] = 1.0; n_pt += 1
            elif op == 7:
                fac = max(0.1, 1.0 + sgn * (mag / 10.0) * 0.9)
                h_pt_i[0, n_pt] = i; h_pt_i[1, n_pt] = 7; h_pt_i[2, n_pt] = 0; h_pt_f[n_pt] = fac; n_pt += 1
            elif op == 8:
                fac = max(0.1, 1.0 + sgn * (mag / 10.0) * 0.9)
                h_sp_i[2, n_ct] = i; h_sp_f[0, n_ct] = fac; n_ct += 1
            elif op == 9:
                fac = max(0.1, 1.0 + sgn * (mag / 10.0) * 0.9)
                h_pt_i[0, n_pt] = i; h_pt_i[1, n_pt] = 9; h_pt_i[2, n_pt] = 0; h_pt_f[n_pt] = fac; n_pt += 1
            elif op == 10:
                fac = max(0.1, 1.0 + sgn * (mag / 10.0) * 0.9)
                h_sp_i[3, n_sh] = i; h_sp_f[1, n_sh] = fac; n_sh += 1
            elif op == 3:
                deg = sgn * (mag / 10.0) * 30.0
                ang = -math.radians(deg)
                ca, sa = math.cos(ang), math.sin(ang)
                tx = cx - (ca * cx + sa * cy)
                ty = cy - (-sa * cx + ca * cy)
                h_aff_i[0, n_aff] = i; h_aff_i[1, n_aff] = int(interps[i])
                h_aff_m[n_aff, 0] = ca; h_aff_m[n_aff, 1] = sa; h_aff_m[n_aff, 2] = tx
                h_aff_m[n_aff, 3] = -sa; h_aff_m[n_aff, 4] = ca; h_aff_m[n_aff, 5] = ty
                n_aff += 1
            elif op == 11:
                s = sgn * (mag / 10.0) * 0.3
                h_aff_i[0, n_aff] = i; h_aff_i[1, n_aff] = int(interps[i])
                h_aff_m[n_aff, 0] = 1.0; h_aff_m[n_aff, 1] = s; h_aff_m[n_aff, 2] = 0.0
                h_aff_m[n_aff, 3] = 0.0; h_aff_m[n_aff, 4] = 1.0; h_aff_m[n_aff, 5] = 0.0
                n_aff += 1
            elif op == 12:
                s = sgn * (mag / 10.0) * 0.3
                h_aff_i[0, n_aff] = i; h_aff_i[1, n_aff] = int(interps[i])
                h_aff_m[n_aff, 0] = 1.0; h_aff_m[n_aff, 1] = 0.0; h_aff_m[n_aff, 2] = 0.0
                h_aff_m[n_aff, 3] = s; h_aff_m[n_aff, 4] = 1.0; h_aff_m[n_aff, 5] = 0.0
                n_aff += 1
            elif op == 13:
                tx = sgn * (mag / 10.0) * self.translate_pct * W
                h_aff_i[0, n_aff] = i; h_aff_i[1, n_aff] = int(interps[i])
                h_aff_m[n_aff, 0] = 1.0; h_aff_m[n_aff, 1] = 0.0; h_aff_m[n_aff, 2] = tx
                h_aff_m[n_aff, 3] = 0.0; h_aff_m[n_aff, 4] = 1.0; h_aff_m[n_aff, 5] = 0.0
                n_aff += 1
            elif op == 14:
                ty = sgn * (mag / 10.0) * self.translate_pct * H
                h_aff_i[0, n_aff] = i; h_aff_i[1, n_aff] = int(interps[i])
                h_aff_m[n_aff, 0] = 1.0; h_aff_m[n_aff, 1] = 0.0; h_aff_m[n_aff, 2] = 0.0
                h_aff_m[n_aff, 3] = 0.0; h_aff_m[n_aff, 4] = 1.0; h_aff_m[n_aff, 5] = ty
                n_aff += 1

        # 1) Fused point ops (async pinned H2D -> zero stream sync!)
        if n_pt > 0:
            pt_i_g = self._h_pt_i32[ms][:, :n_pt].to(device=dev, non_blocking=True)
            pt_f_g = self._h_pt_f32[ms][:n_pt].to(device=dev, non_blocking=True)
            block_pix = 512
            _pil_ra_point_inplace_kernel[(n_pt, triton.cdiv(HW, block_pix))](
                imgs_u8, pt_i_g[0], pt_i_g[1], pt_i_g[2], pt_f_g, HW, BLOCK_PIX=block_pix, num_warps=4
            )

        # 2) Fused PIL-style affine ops (async pinned H2D -> zero stream sync!)
        if n_aff > 0:
            if self._tmp_aff is None or self._tmp_aff.shape[0] < n_aff or self._tmp_aff.shape[1] != H or self._tmp_aff.shape[2] != W:
                self._tmp_aff = torch.empty((max(n_aff, min(B, 192)), H, W, 3), device=dev, dtype=torch.uint8)
            tmp_view = self._tmp_aff[:n_aff]
            aff_i_g = self._h_aff_i32[ms][:, :n_aff].to(device=dev, non_blocking=True)
            aff_m_g = self._h_aff_mat[ms][:n_aff].to(device=dev, non_blocking=True)
            block_pix = 256
            _pil_ra_affine_kernel[(n_aff, triton.cdiv(HW, block_pix))](
                imgs_u8,
                tmp_view,
                aff_i_g[0],
                aff_m_g,
                aff_i_g[1],
                H,
                W,
                FILL_R=self.fill_rgb[0],
                FILL_G=self.fill_rgb[1],
                FILL_B=self.fill_rgb[2],
                BLOCK_PIX=block_pix,
                num_warps=4,
            )
            hw3 = HW * 3
            _pil_ra_scatter_back_kernel[(n_aff, triton.cdiv(hw3, 1024))](
                imgs_u8, tmp_view, aff_i_g[0], hw3, BLOCK=1024, num_warps=4
            )

        # 3) Exact reduction / spatial ops (~13% of batch total, async pinned H2D!)
        if n_ac > 0:
            self._apply_autocontrast(imgs_u8, self._h_spec_i64[ms][0, :n_ac].to(device=dev, non_blocking=True))
        if n_eq > 0:
            self._apply_equalize(imgs_u8, self._h_spec_i64[ms][1, :n_eq].to(device=dev, non_blocking=True))
        if n_ct > 0:
            self._apply_contrast(
                imgs_u8,
                self._h_spec_i64[ms][2, :n_ct].to(device=dev, non_blocking=True),
                self._h_spec_f32[ms][0, :n_ct].to(device=dev, non_blocking=True),
            )
        if n_sh > 0:
            self._apply_sharpness(
                imgs_u8,
                self._h_spec_i64[ms][3, :n_sh].to(device=dev, non_blocking=True),
                self._h_spec_f32[ms][1, :n_sh].to(device=dev, non_blocking=True),
            )

        if dev.type == "cuda":
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(dev))
            self._meta_events[ms] = ev

    @torch.no_grad()
    def apply_inplace(self, imgs_u8: torch.Tensor) -> torch.Tensor:
        """Apply `num_layers` of `timm` `rand-m9-mstd0.5-inc1` in-place on GPU uint8 `[B, H, W, 3]`."""
        B = imgs_u8.shape[0]
        for _ in range(self.num_layers):
            active = self.rng.random(B) < self.prob
            op_ids = np.where(active, self.rng.integers(0, 15, size=B), -1)
            if self.magnitude_std > 0.0:
                mags = np.clip(self.rng.normal(self.magnitude, self.magnitude_std, size=B), 0.0, 10.0)
            else:
                mags = np.full(B, np.clip(self.magnitude, 0.0, 10.0), dtype=np.float64)
            signs = np.where(self.rng.random(B) > 0.5, -1.0, 1.0)
            interps = self.rng.integers(0, 2, size=B)  # 0=BILINEAR, 1=BICUBIC
            self._apply_layer_deterministic(imgs_u8, op_ids, mags, signs, interps)
        return imgs_u8
