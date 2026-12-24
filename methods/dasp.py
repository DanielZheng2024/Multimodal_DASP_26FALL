"""DASP (He, Guo and Jin, 2026). Shared adapters and single-side update."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LowRankAdapter(nn.Module):
    def __init__(self, dim=768, rank=32):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(3))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(F.relu(self.down(x)))


def redundancy(audio, video):
    """RMS off-diagonal similarity between active feature dimensions."""
    std = torch.cat((audio, video)).std(dim=0)
    active = std > std.max() * 0.05
    if active.sum() < 2:
        return 0.0, 0.0

    def score(features):
        x = F.normalize(features[:, active], dim=0)
        correlations = x.T @ x
        off_diagonal = ~torch.eye(len(correlations), device=x.device, dtype=torch.bool)
        return correlations[off_diagonal].square().mean().sqrt().item()

    return score(audio), score(video)


def relative_side(ra, rv, delta):
    if abs(ra - rv) <= delta:
        return None
    return "a" if ra > rv else "v"


class DASP:
    def __init__(self, model, config, scaler):
        self.model = model
        self.config = config
        self.scaler = scaler
        self.internal = nn.ModuleDict({s: LowRankAdapter() for s in "av"}).cuda()
        self.external = nn.ModuleDict({s: nn.Linear(768, 768, bias=False) for s in "av"}).cuda()
        for layer in self.external.values():
            nn.init.zeros_(layer.weight)
        self.optimizer = torch.optim.Adam(self.optimizer_groups(), lr=config["lr"])

    def optimizer_groups(self):
        return [{"params": [*self.external.parameters(), *self.internal.parameters()]}]

    def objective(self, logits):
        # Separate softmax paths preserve DASP's mixed-precision gradients.
        entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
        marginal = logits.softmax(1).clamp(1e-7, 1 - 1e-7).mean(0)
        diversity = (marginal * marginal.log()).sum()
        return diversity + self.config["lambda_ent"] * entropy

    def plastic(self, side, features):
        return self.apply_adapter(side, features.tokens)

    def apply_adapter(self, side, x):
        # Freeze the stable residual while keeping the identity path differentiable.
        with torch.no_grad():
            residual = self.internal[side](x)
        x = x + residual
        return x + self.external[side](x)

    def single(self, features, side):
        stable = "v" if side == "a" else "a"
        x = features[stable].tokens
        reference = self.model.decode(x)
        tokens = {side: self.plastic(side, features[side]), stable: x + self.internal[stable](x)}
        adapted = self.model.decode(tokens[stable])
        kl = F.kl_div(adapted.log_softmax(1), reference.softmax(1), reduction="batchmean")
        logits = self.model.decode(torch.cat((tokens["a"], tokens["v"]), dim=1))
        return logits, self.objective(logits) + self.config["lambda_kl"] * kl

    def update(self, loss):
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

    def __call__(self, audio, video):
        with torch.autocast("cuda"):
            features = self.model.encode(audio, video)
            a, v = features["a"], features["v"]
            ra, rv = redundancy(a.embedding, v.embedding)
            side = relative_side(ra, rv, self.config["delta"])
            if side is None:
                return self.model.decode(torch.cat((a.tokens, v.tokens), dim=1))
            logits, loss = self.single(features, side)
        self.update(loss)
        return logits.detach()
