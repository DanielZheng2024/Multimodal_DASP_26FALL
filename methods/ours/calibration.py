"""Adapt a private copy of the last four blocks' LayerNorm parameters."""

import torch
from torch import nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint


class CalibratedTail:
    depth = 4
    target = 0.03

    def __init__(self, blocks, lr):
        self.blocks = list(blocks)[-self.depth :]
        self.source = []
        self.norms = []
        for block in self.blocks:
            params = {}
            for name, p in block.named_parameters():
                if name.startswith(("norm1.", "norm2.")):
                    self.source.append(p)
                    params[name] = nn.Parameter(p.detach().clone())
            self.norms.append(params)
        self.group = {"params": [p for norm in self.norms for p in norm.values()], "lr": lr}
        self.calibrated = False

    def __call__(self, x):
        for block, params in zip(self.blocks, self.norms):
            x = checkpoint(functional_call, block, params, (x,), use_reentrant=False)
        return x

    @torch.no_grad()
    def calibrate(self, features):
        """Rescale the first Adam step and subsequent LR by the same factor."""
        params = self.group["params"]
        deltas = [p - initial for p, initial in zip(params, self.source)]
        before = features.tokens.float()
        norm = before.norm()
        trials = {}

        def apply(scale):
            for p, initial, delta in zip(params, self.source, deltas):
                p.copy_(initial + scale * delta)

        def measure(scale):
            apply(scale)
            with torch.autocast("cuda"):
                after = self(features.prefix)
            trials[scale] = ((after.float() - before).norm() / norm).item()
            return trials[scale]

        low, high = 0.0, 1.0
        value = measure(high)
        while value < self.target and high < 64:
            low, high = high, high * 2
            value = measure(high)
        for _ in range(8):
            if abs(value - self.target) <= 0.05 * self.target:
                break
            mid = (low + high) / 2
            value = measure(mid)
            if value < self.target:
                low = mid
            else:
                high = mid
        best = min(trials, key=lambda scale: abs(trials[scale] - self.target))
        apply(best)
        self.group["lr"] *= best
        self.calibrated = True
