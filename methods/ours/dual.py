"""Four-state routing, bilateral adaptation and sample-level selection."""

import torch

from ..dasp import DASP, redundancy
from .calibration import CalibratedTail
from .routing import batch_route, mixed_route


class Dual(DASP):
    def __init__(self, model, config, scaler, method, reference=None):
        self.method = method
        self.reference = reference
        self.tails = {}
        if method not in ("dual", "no_ln"):
            self.tails = {
                "a": CalibratedTail(model.blocks_a, config["lr"]),
                "v": CalibratedTail(model.blocks_v, config["lr"]),
            }
        super().__init__(model, config, scaler)

    def optimizer_groups(self):
        self.external_groups = {s: {"params": list(self.external[s].parameters())} for s in "av"}
        return [
            *self.external_groups.values(),
            {"params": list(self.internal.parameters())},
            *(tail.group for tail in self.tails.values()),
        ]

    def route(self, features):
        cfg = self.config
        a, v = features["a"].embedding, features["v"].embedding
        thresholds = cfg["thresholds"]
        if self.method != "dual" and len(a) == cfg["batch_size"]:
            thresholds = cfg.get("full_batch_thresholds", thresholds)
        ra, rv = redundancy(a, v)
        route = batch_route(ra, rv, thresholds, cfg["delta"], dual_only=self.method == "dual")
        if self.reference is not None:
            return mixed_route(route, features, self.reference, cfg, self.method)
        return route, None

    def set_rates(self, route):
        if self.method == "dual":
            multipliers = (4, 4)
        elif route == "both" and self.method != "fixed_lr":
            multipliers = self.config["both_lr"]
        else:
            multipliers = self.config["single_lr"]
        for side, multiplier in zip("av", multipliers):
            self.external_groups[side]["lr"] = self.config["lr"] * multiplier

    def plastic(self, side, features):
        x = self.tails[side](features.prefix) if self.tails else features.tokens
        return self.apply_adapter(side, x)

    def bilateral(self, features, masks):
        tokens = {}
        for s in "av":
            if masks is None:
                tokens[s] = self.plastic(s, features[s])
            elif masks[s].any():
                adapted = self.plastic(s, features[s])
                tokens[s] = torch.where(masks[s][:, None, None], adapted, features[s].tokens)
            else:
                tokens[s] = features[s].tokens
        logits = self.model.decode(torch.cat((tokens["a"], tokens["v"]), dim=1))
        if masks is None:
            return logits, self.objective(logits)
        active = masks["a"] | masks["v"]
        # With one selected clip, use its adapted prediction but skip the update.
        loss = self.objective(logits[active]) if active.sum() >= 2 else None
        return logits, loss

    def __call__(self, audio, video):
        with torch.autocast("cuda"):
            features = self.model.encode(audio, video, CalibratedTail.depth if self.tails else 0)
            route, masks = self.route(features)
            if route is None:
                return self.model.decode(torch.cat([features[s].tokens for s in "av"], dim=1))

            self.set_rates(route)
            sides = ("a", "v") if route == "both" else (route,)
            if masks is not None:
                sides = [s for s in sides if masks[s].any()]
            if route == "both":
                logits, loss = self.bilateral(features, masks)
            else:
                logits, loss = self.single(features, route)

        if loss is not None:
            scale = self.scaler.get_scale()
            self.update(loss)
            # An AMP overflow skips the Adam step. Calibrate on the first actual update.
            if self.tails and self.scaler.get_scale() >= scale:
                for s in sides:
                    if not self.tails[s].calibrated:
                        self.tails[s].calibrate(features[s])
        return logits.detach()
