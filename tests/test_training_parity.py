"""Regression tests for per-replica BN, MESA and optimizer-step ordering."""

import contextlib
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

from timm.bits import TrainServices, TrainState, Updater, UpdaterXla, updater_xla
from timm.models.carenet import ConvLayer2D
from timm.utils import ModelEmaV2

from care.ops import FastModelEmaV2, optimize_carenet
from care.ops.replica_bn import BatchNormReplicas
from scripts.train_care_fast import capture_train_graph, make_step_fn
from training.train import train_one_epoch


class TestTrainingParity(unittest.TestCase):
    def test_ema_uses_forward_kernel(self):
        # The training model has a separate buffer for the effective kernel.
        # Softplus is nonlinear, so rebuilding from averaged branches changes it.
        for fused in (False, True):
            with self.subTest(fused=fused), torch.no_grad():
                net = ConvLayer2D(3, 4, kernel_size=1, norm=None, act_layer=None)
                if fused:
                    optimize_carenet(net)
                layer = net.conv
                ema = FastModelEmaV2(net, decay=0.75)
                expected = layer.weight.clone()
                for p1, p2 in [(2.0, -1.0), (0.5, 1.0), (-2.0, 2.0)]:
                    layer.p1.fill_(p1)
                    layer.p2.fill_(p2)
                    kernel = layer.p3 + layer.p1 * F.softplus(layer.p2)
                    x = torch.ones(2, 3, 3, 3)
                    net(x)
                    layer.p3.add_(0.25)  # optimizer step, after forward
                    ema.update(net)
                    expected.lerp_(kernel, 0.25)
                    torch.testing.assert_close(ema.module.conv.weight, expected)
                    torch.testing.assert_close(ema.module(x), F.conv2d(x, expected))
                shadow = ema.module.conv
                recomputed = shadow.p3 + shadow.p1 * F.softplus(shadow.p2)
                self.assertFalse(torch.allclose(recomputed, expected))

    def test_replica_bn_and_mesa(self):
        for replicas in (2, 3):
            with self.subTest(replicas=replicas), torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                self._compare_replicas(replicas)

    def _compare_replicas(self, replicas):
        model = nn.Sequential(
            ConvLayer2D(3, 4, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 5)
        )
        ema = FastModelEmaV2(model, decay=0.8)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        keys = list(model.state_dict())
        bn = BatchNormReplicas(model, ema, replicas)
        # Independent modules are the reference. Only their gradients are
        # averaged at each optimizer step, just as with separate DDP ranks.
        students = [copy.deepcopy(model) for _ in range(replicas)]
        teachers = [ModelEmaV2(m, decay=ema.decay) for m in students]
        opts = [torch.optim.SGD(m.parameters(), lr=0.1) for m in students]
        for epoch in range(2):
            for step in range(3):
                inputs = [
                    (torch.randn(4, 3, 5, 7) + 2 * i, torch.randn(4, 5).softmax(-1))
                    for i in range(replicas)
                ]
                for i, (x, target) in enumerate(inputs):
                    student, teacher = students[i], teachers[i]
                    torch.testing.assert_close(model[0].norm.state_dict(), student[0].norm.state_dict())
                    torch.testing.assert_close(ema.module.state_dict(), teacher.module.state_dict())
                    logits = student(x)
                    loss = F.cross_entropy(logits, target)
                    if epoch:
                        loss = loss + F.cross_entropy(logits, teacher.module(x).detach().softmax(-1))
                    loss.backward()
                    actual = make_step_fn(
                        model, model, ema, opt, x, target, clip_grad=0.0, mesa_active=bool(epoch),
                        mesa_scale=1.0, precision="fp32", grad_accum=replicas,
                        is_final_micro=i == replicas - 1, bn_replicas=bn,
                    )()
                    torch.testing.assert_close(actual * replicas, loss.detach())

                for group in zip(*(m.parameters() for m in students)):
                    grad = torch.stack([p.grad for p in group]).mean(0)
                    for p in group:
                        p.grad.copy_(grad)
                for student, teacher, optimizer in zip(students, teachers, opts):
                    optimizer.step()
                    optimizer.zero_grad()
                    teacher.update(student)
                self.assertEqual(model[0].norm.num_batches_tracked.item(), 3 * epoch + step + 1)
                torch.testing.assert_close(model.state_dict(), students[0].state_dict())
                torch.testing.assert_close(ema.module.state_dict(), teachers[0].module.state_dict())

            bn.reduce_local()
            for actual, refs in ((model, students), (ema.module, [t.module for t in teachers])):
                self.assertEqual(list(actual.state_dict()), keys)
                for name in ("running_mean", "running_var"):
                    buffers = [getattr(r[0].norm, name) for r in refs]
                    mean = torch.stack(buffers).mean(0)
                    torch.testing.assert_close(getattr(actual[0].norm, name), mean)
                    for buf in buffers:
                        buf.copy_(mean)
            bn.reset()

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA graphs")
    def test_replica_graph_replay(self):
        # Replay the same non-final graph twice per step. A captured Python
        # slot index would silently use the same teacher for both batches.
        model = nn.Sequential(
            ConvLayer2D(3, 16, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 5)
        ).cuda().to(memory_format=torch.channels_last)
        optimize_carenet(model)
        ref = copy.deepcopy(model)
        ema = FastModelEmaV2(model, decay=0.8)
        ref_ema = FastModelEmaV2(ref, decay=0.8)
        bn = BatchNormReplicas(model, ema, 3)
        ref_bn = BatchNormReplicas(ref, ref_ema, 3)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        ref_opt = torch.optim.SGD(ref.parameters(), lr=0.1)
        x = torch.zeros(8, 3, 8, 8, device="cuda").to(memory_format=torch.channels_last)
        target = torch.full((8, 5), 0.2, device="cuda")
        stream = torch.cuda.Stream()
        args = {"clip_grad": 0.0, "mesa_active": True, "mesa_scale": 1.0, "precision": "fp32", "grad_accum": 3}
        accum, loss_accum, final, loss_final = capture_train_graph(
            model, model, ema, opt, x, target, compute_stream=stream, bn_replicas=bn, **args
        )
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                for i in range(3):
                    x.normal_(mean=float(i * 2))
                    target.copy_(torch.randn_like(target).softmax(-1))
                    expected = make_step_fn(
                        ref, ref, ref_ema, ref_opt, x, target, is_final_micro=i == 2, bn_replicas=ref_bn, **args
                    )()
                    (final if i == 2 else accum).replay()
                    torch.testing.assert_close(loss_final if i == 2 else loss_accum, expected)
            bn.reduce_local()
            ref_bn.reduce_local()
        torch.cuda.current_stream().wait_stream(stream)
        torch.testing.assert_close(model.state_dict(), ref.state_dict())
        torch.testing.assert_close(ema.module.state_dict(), ref_ema.module.state_dict())

    def test_ema_callback_uses_current_step(self):
        class StepQueue:
            def __init__(self):
                self.pending = []

            def add_step_closure(self, fn, args):
                self.pending.append((fn, args))

            def mark_step(self):
                callbacks, self.pending = self.pending, []
                for fn, args in callbacks:
                    fn(*args)

            def reduce_gradients(self, optimizer):
                pass

        for updater in (Updater, UpdaterXla):
            queue = StepQueue()
            with self.subTest(updater=updater), patch.object(updater_xla, "xm", queue):
                model = nn.Linear(1, 1, bias=False)
                nn.init.zeros_(model.weight)
                opt = torch.optim.SGD(model.parameters(), lr=1.0)
                seen, steps = [], []
                state = TrainState(
                    model=model, updater=updater(model, opt),
                    train_loss=lambda output, target: -output.mean(),
                    model_ema=SimpleNamespace(update=lambda m, seen=seen: seen.append(m.weight.item())),
                    lr_scheduler=SimpleNamespace(step_update=lambda num_updates, steps=steps: steps.append(num_updates)),
                )
                env = SimpleNamespace(autocast=contextlib.nullcontext, primary=True)
                loader = [(torch.ones(2, 1), torch.zeros(2))] * 3
                for epoch in range(2):
                    state.epoch = epoch
                    metrics = train_one_epoch(state, TrainServices(), loader, env)
                    self.assertEqual(metrics["loss"], -1 - 3 * epoch)
                    self.assertEqual(queue.pending, [])
                self.assertEqual(seen, list(range(1, 7)))
                self.assertEqual(steps, seen)
                self.assertEqual(state.step_count_global, 6)
