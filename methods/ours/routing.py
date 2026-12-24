"""Batch and sample decisions from frozen unimodal embeddings."""

import torch
from torch.nn.functional import normalize

from ..dasp import relative_side


def batch_route(ra, rv, thresholds, delta, *, dual_only=False):
    audio, video = ra >= thresholds[0], rv >= thresholds[1]
    if audio and video:
        return "both"
    if audio or video:
        if dual_only and abs(ra - rv) <= delta:
            return None
        return "a" if audio else "v"
    return None if dual_only else relative_side(ra, rv, delta)


class Reference:
    """Center on the first half and estimate tail ranks on the second half."""

    def __init__(self, clean):
        center, reference = clean.float().chunk(2)
        self.center = center.mean(0)
        self.reference = normalize(reference - self.center, dim=1)

    @torch.no_grad()
    def flags(self, features, alpha):
        with torch.autocast("cuda", enabled=False):
            x = normalize(features.float() - self.center, dim=1)
            # Remove the current clip from its own batch direction.
            direction = normalize(x.sum(0) - x, dim=1)
            score = (x * direction).sum(1)
            projections = self.reference @ direction.T
            rank = 1 + (projections >= score).sum(0)
            return rank.float() / (1 + len(self.reference)) <= alpha


def mixed_route(route, features, reference, config, method):
    flags = {s: reference[s].flags(features[s].embedding, config["tail_probability"]) for s in "av"}
    # Both sides can shift even if their flagged clips do not overlap.
    if all(flags[s].sum() > n for s, n in zip("av", config["count_limits"])):
        route = "both"
    if route != "both" or method == "whole":
        return route, None
    if method == "clip":
        active = flags["a"] | flags["v"]
        return route, {"a": active, "v": active}
    return route, flags
