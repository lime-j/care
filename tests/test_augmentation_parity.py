"""Run with CUDA or set TRITON_INTERPRET=1 to check the kernels on CPU."""

import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from care.ops.gpu_aug import GPUOfficialBatchAugment
from care.ops.gpu_pil_randaug import HAS_TRITON, GPUPILRandAugment

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
USE_CUDA = not INTERPRET and torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
AUTO_AUGMENT = Path(__file__).resolve().parents[1] / "training/timm/data/auto_augment.py"


class TestAugmentParity(unittest.TestCase):
    def test_rank_erasure_generators(self):
        def sample(rank, global_seed):
            torch.manual_seed(global_seed)
            aug = GPUOfficialBatchAugment(DEVICE, seed=42 + 9973 * rank)
            return torch.stack([aug._sample_re_boxes_gpu(512, 224, 224) for _ in range(16)])

        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if USE_CUDA else []):
            first = sample(0, 42)
            other = sample(1, 42)
            self.assertTrue(torch.equal(first, sample(0, 99)))
        erased = first[..., 1] > first[..., 0]
        both = erased & (other[..., 1] > other[..., 0])
        self.assertLess(abs(erased.float().mean().item() - 0.25), 0.025)
        self.assertLess(abs(both.float().mean().item() - 0.0625), 0.02)
        self.assertFalse(torch.equal(first[0], first[1]))
        self.assertTrue(((first >= 0) & (first <= 224)).all().item())

    def test_reject_invalid_erasure_proposals(self):
        aug = GPUOfficialBatchAugment(DEVICE, seed=42, re_prob=1.0)
        aug.re_min_area = aug.re_max_area = 1.0
        boxes = aug._sample_re_boxes_gpu(512, 224, 224)
        self.assertTrue(torch.equal(boxes[:, ::2], boxes[:, 1::2]))

    def test_erasing_in_batch_pipeline(self):
        def apply(seed):
            aug = GPUOfficialBatchAugment(DEVICE, img_size=32, seed=seed, re_prob=1.0)
            x = torch.zeros((16, 32, 32, 3), device=DEVICE, dtype=torch.uint8)
            out = torch.empty((16, 3, 32, 32), device=DEVICE, memory_format=torch.channels_last)
            target = torch.empty((16, 1000), device=DEVICE)
            aug.augment_into(x, torch.arange(16, device=DEVICE), out, target, mixup_enabled=False)
            return out

        a = apply(42)
        torch.testing.assert_close(a, apply(42), rtol=0, atol=0)
        self.assertFalse(torch.equal(a, apply(42 + 9973)))
        self.assertTrue(torch.isfinite(a).all())

    def test_posterize_at_maximum_strength(self):
        posterize = runpy.run_path(str(AUTO_AUGMENT))["posterize"]
        white = Image.new("RGB", (1, 1), "white")
        self.assertEqual(posterize(white, 0).getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(posterize(white, 1).getpixel((0, 0)), (128, 128, 128))

    @unittest.skipUnless(HAS_TRITON and (USE_CUDA or INTERPRET), "Requires CUDA or Triton interpreter")
    def test_increasing_policy_against_timm(self):
        aug = GPUPILRandAugment(DEVICE)
        ref = runpy.run_path(str(AUTO_AUGMENT))["rand_augment_transform"]
        ops = ref("rand-m9-mstd0.5-inc1", {"img_mean": aug.fill_rgb}).ops
        self.assertEqual(len(ops), 15)
        # Exercise mixed batches, a no-op slot, both affine filters and both signs.
        rng = np.random.default_rng(192)
        images = rng.integers(0, 256, (16, 32, 32, 3), dtype=np.uint8)
        for interp_id, interp in enumerate((Image.Resampling.BILINEAR, Image.Resampling.BICUBIC)):
            for sign in (-1, 1):
                mags = np.full(16, 9.0)
                if sign < 0:
                    mags[5] = 10.0  # PosterizeIncreasing after the no-op
                actual = torch.tensor(images, device=DEVICE)
                aug._apply_layer_deterministic(
                    actual, np.arange(-1, 15), mags, np.full(16, sign), np.full(16, interp_id)
                )
                result = actual.cpu().numpy().astype(np.int16)
                np.testing.assert_array_equal(result[0], images[0])
                for i, op in enumerate(ops):
                    op.prob, op.magnitude_std, op.magnitude = 1.0, 0.0, mags[i + 1]
                    op.kwargs["resample"] = interp
                    with self.subTest(op=op.name, sign=sign, interp=interp):
                        with patch("random.random", return_value=0.25 if sign == 1 else 0.75):
                            expected = np.asarray(op(Image.fromarray(images[i + 1])))
                        error = np.abs(result[i + 1] - expected)
                        self.assertLessEqual(error.max(), 1)
                        self.assertLess(error.mean(), 0.05)

    @unittest.skipUnless(HAS_TRITON and (USE_CUDA or INTERPRET), "Requires CUDA or Triton interpreter")
    def test_bicubic_rotation(self):
        image = np.random.default_rng(47).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        aug = GPUPILRandAugment(DEVICE)
        x = torch.tensor(image[None], device=DEVICE)
        aug._apply_layer_deterministic(
            x, np.array([3]), np.array([9.0]), np.array([1.0]), np.array([1])
        )
        ref = Image.fromarray(image).rotate(
            27.0, resample=Image.Resampling.BICUBIC, fillcolor=aug.fill_rgb
        )
        error = np.abs(x.cpu().numpy()[0].astype(np.int16) - np.asarray(ref))
        self.assertLessEqual(error.max(), 1)
        self.assertLess(error.mean(), 0.01)


if __name__ == "__main__":
    unittest.main()
