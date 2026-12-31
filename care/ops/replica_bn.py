"""Per-replica BatchNorm histories for gradient accumulation with an EMA teacher."""

from __future__ import annotations

import torch
from torch import nn

from .fused_ema import FastModelEmaV2


class BatchNormReplicas:
    """Give each accumulation position its own student and teacher BN buffers.

    The active replica always occupies the original module buffers. Copying the
    contents keeps their addresses stable for DDP, EMA and CUDA graph replay.
    After a full optimizer step the first replica is active again. Only the
    reduced state is checkpointed, at epoch boundaries.
    """

    def __init__(self, model: nn.Module, ema: FastModelEmaV2, replicas: int):
        if replicas < 2:
            raise ValueError("Use BatchNormReplicas with at least two micro-batches")
        self.decay = ema.decay
        self._student = []
        self._teacher = []
        self._counts = []
        self._teacher_counts = []
        for name, bn in model.named_modules():
            if not isinstance(bn, nn.modules.batchnorm._BatchNorm) or not bn.track_running_stats:
                continue
            teacher = ema.module.get_submodule(name)
            self._student.extend((bn.running_mean, bn.running_var))
            self._teacher.extend((teacher.running_mean, teacher.running_var))
            self._counts.append(bn.num_batches_tracked)
            self._teacher_counts.append(teacher.num_batches_tracked)

        self._stats = self._student + self._teacher
        self._live = self._stats + self._counts + self._teacher_counts
        self._history = [[t.clone() for t in self._live] for _ in range(replicas - 1)]
        self._scratch = [torch.empty_like(t) for t in self._live]

    @torch.no_grad()
    def reset(self):
        """Seed all replicas from the loaded, restored or globally reduced state."""
        if self._live:
            for slot in self._history:
                torch._foreach_copy_(slot, self._live)

    @torch.no_grad()
    def advance(self, is_final_micro: bool):
        """Run after backward and, on the final micro-batch, after ema.update()."""
        if not self._live:
            return
        if not is_final_micro:
            # The last replica gets this update through the normal full EMA.
            # The other replicas only need BN updates. All weights are shared.
            torch._foreach_lerp_(self._teacher, self._student, 1.0 - self.decay)
            torch._foreach_copy_(self._teacher_counts, self._counts)

        # A Python index would freeze at capture time when the same graph is
        # replayed for several non-final micro-batches.
        torch._foreach_copy_(self._scratch, self._live)
        dest = self._live
        for slot in self._history:
            torch._foreach_copy_(dest, slot)
            dest = slot
        torch._foreach_copy_(dest, self._scratch)

    @torch.no_grad()
    def reduce_local(self):
        """Average replica statistics before dist_bn=reduce. Counters are per replica."""
        if self._stats:
            for slot in self._history:
                torch._foreach_add_(self._stats, slot[:len(self._stats)])
            torch._foreach_div_(self._stats, len(self._history) + 1)
