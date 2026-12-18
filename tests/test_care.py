import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from care import CaReConv2d, CaReNet, merge
from care.checkpoint import load_model


class TestCaRe(unittest.TestCase):
    def test_gradients_and_merge_after_update(self):
        layer = CaReConv2d(4, 4, 3, padding=1, groups=4).double()
        x = torch.randn(2, 4, 7, 9, dtype=torch.double)
        layer(x).square().mean().backward()
        for p in layer.parameters():
            self.assertGreater(p.grad.abs().sum().item(), 0)
        torch.optim.SGD(layer.parameters(), lr=0.1).step()
        conv = merge(layer)
        self.assertIsInstance(conv, nn.Conv2d)
        self.assertTrue(layer.training)
        torch.testing.assert_close(layer(x), conv(x))

    @torch.no_grad()
    def test_variants(self):
        for variant, count in zip(
            ("m1", "m2", "m3", "m4"), (6672944, 13897840, 16593116, 19502620)
        ):
            with self.subTest(variant=variant):
                net = CaReNet(variant).eval()
                x = torch.randn(1, 3, 224, 224)
                deployed = merge(net)
                self.assertFalse(
                    any(isinstance(m, CaReConv2d) for m in deployed.modules())
                )
                self.assertEqual(sum(p.numel() for p in deployed.parameters()), count)
                torch.testing.assert_close(net(x), deployed(x))

    @torch.no_grad()
    def test_legacy_cache_and_export(self):
        net = CaReNet("m1", 3).eval()
        state = net.state_dict()
        for name, m in net.named_modules():
            if isinstance(m, CaReConv2d):
                state[name + ".weight"] = torch.zeros_like(m.p1)
        x = torch.randn(1, 3, 64, 96)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(
                {"state_dict_ema": {"module." + k: v for k, v in state.items()}}, path
            )
            torch.testing.assert_close(load_model(path, "m1", 3)(x), net(x))
            cached = load_model(path, "m1", 3, cached=True)
            self.assertEqual(cached.patch_embed.conv[0].conv.weight.count_nonzero(), 0)
            torch.save({"train_cfg": {}, "model": state, "model_ema": state}, path)
            torch.testing.assert_close(load_model(path, "m1", 3)(x), cached(x))
            torch.testing.assert_close(
                load_model(path, "m1", 3, cached=False)(x), net(x)
            )
            torch.save(merge(net).state_dict(), path)
            torch.testing.assert_close(load_model(path, "m1", 3)(x), net(x))
