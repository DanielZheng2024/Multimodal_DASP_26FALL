"""P1 calibrated LN, P2 partial supervision, P3 causal feature replay."""
from collections import deque
import math

import torch
from torch.nn import functional as F

from dasp_roadmap import RoadmapDASP


VARIANTS = {"baseline": {"family": "reference"}, "control": {"family": "reference"},
            "plastic_lr4": {"family": "reference", "plastic_lr": 4},
            "ln4_plain_lr1": {"family": "control", "ln_layers": 4, "plastic_lr": 1}}
for depth in (4, 8, 11):
    for percent in (1, 3):
        for plastic in (0, 1):
            VARIANTS[f"ln{depth}_p{percent}_ext{plastic}"] = {
                "family": "ln", "ln_layers": depth, "target": percent/100,
                "calibrate": "ln", "plastic_lr": plastic}
for percent in (1, 3):
    VARIANTS[f"external_p{percent}"] = {"family": "matched_step", "plastic_lr": 1,
                                       "calibrate": "external", "target": percent/100}
for name, settings in {
    "set5": {}, "set5_soft": {"soft_set": True}, "nucleus90": {"set_mode": "nucleus"},
    "set5_cond": {"conditional_entropy": True},
    "set5_soft_cond": {"soft_set": True, "conditional_entropy": True},
    "random5": {"set_mode": "random", "family": "set_control"},
}.items():
    VARIANTS[name] = {"family": "sets", "plastic_lr": 4, "set_weight": .5,
                      "set_mode": "top5", **settings}
VARIANTS["repeat_current"] = {"family": "replay_control", "plastic_lr": 4, "replay": "current"}
VARIANTS["replay_history"] = {"family": "replay", "plastic_lr": 4, "replay": "history"}


def candidate_mask(probabilities, mode="top5", generator=None):
    q = probabilities.detach().float()
    if mode == "random":
        indices = torch.rand(q.shape, device=q.device, generator=generator).topk(5, 1).indices
        return torch.zeros_like(q, dtype=torch.bool).scatter_(1, indices, True)
    if mode == "top5":
        return torch.zeros_like(q, dtype=torch.bool).scatter_(1, q.topk(5, 1).indices, True)
    if mode == "nucleus":
        values, indices = q.sort(1, descending=True)
        include = values.cumsum(1) - values < .90
        return torch.zeros_like(q, dtype=torch.bool).scatter_(1, indices, include)
    raise ValueError(mode)


def set_objectives(logits, mask):
    values = logits.float()
    restricted = values.masked_fill(~mask, -torch.inf)
    log_mass = torch.logsumexp(restricted, 1) - torch.logsumexp(values, 1)
    log_conditional = restricted.log_softmax(1)
    safe_log = log_conditional.masked_fill(~mask, 0)
    entropy = -(log_conditional.exp() * safe_log).sum(1)
    return -log_mass, entropy


class NextDASP(RoadmapDASP):
    def __init__(self, cfg, model, policy):
        self.calibrations = {}
        self._calibration_before = None
        self._source_cache = None
        self._replay_payload = None
        self.history = deque(maxlen=2)
        self.arrivals = 0
        self.encoder_calls = 0
        self.random_seed = int(cfg.RNG_SEED) + 9117
        super().__init__(cfg, model, policy)
        self.set_generator = torch.Generator(device=self.device).manual_seed(self.random_seed)
        self.optimizer.register_step_pre_hook(self._prepare_calibration)
        self.optimizer.register_step_post_hook(self._finish_calibration)

    def configure_model(self):
        super().configure_model()
        if self.policy.get("plastic_lr", 1) == 0:
            for side in ("a", "v"):
                getattr(self.model, "external_adapter_" + side).requires_grad_(False)

    def setup_optimizer(self):
        if self.policy == {"family": "reference"}:
            # Preserve the original single-group optimizer in the disabled control.
            return torch.optim.Adam(self.params, lr=self.cfg.OPTIM.LR,
                                    betas=(self.cfg.OPTIM.BETA, .999), weight_decay=self.cfg.OPTIM.WD)
        return super().setup_optimizer()

    def _audit_gradients(self, optimizer, args, kwargs):
        side = self.last_gate
        reliable = "v" if side == "a" else "a"
        norms = {"plastic": 0., "stable": 0., "encoder_ln": 0.}
        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            if name.startswith(f"external_adapter_{side}"):
                group = "plastic"
            elif name.startswith(f"internal_adapter_{reliable}"):
                group = "stable"
            elif name in self.ln_names and name.startswith(f"module.blocks_{side}."):
                group = "encoder_ln"
            else:
                raise AssertionError(f"Unexpected gradient: {name}")
            assert torch.isfinite(p.grad).all(), name
            norms[group] += float(p.grad.float().square().sum())
        if self.policy.get("plastic_lr", 1) != 0:
            assert norms["plastic"] > 0
        if self.policy.get("ln_layers"):
            assert norms["encoder_ln"] > 0
        self.last["gradient_norms"] = {k: v**.5 for k, v in norms.items()}

    @torch.no_grad()
    def source_forward(self, inputs):
        if self._replay_payload is not None:
            result = self._replay_payload
        else:
            self.encoder_calls += 1
            result = super().source_forward(inputs)
        self._source_cache = result
        return result

    def _calibration_parameters(self, side):
        kind = self.policy["calibrate"]
        if kind == "ln":
            return [(name, p) for name, p in self.model.named_parameters()
                    if name in self.ln_names and name.startswith(f"module.blocks_{side}.")]
        return [(n, p) for n, p in self.model.named_parameters() if n.startswith(f"external_adapter_{side}")]

    @torch.no_grad()
    def _prepare_calibration(self, optimizer, args, kwargs):
        side = self.last_gate
        if not self.policy.get("calibrate") or side in self.calibrations:
            self._calibration_before = None
            return
        source = self._source_cache[1 if side == "a" else 2]
        with torch.amp.autocast("cuda"):
            if self.policy["calibrate"] == "ln":
                before = self._adapted_tail(side)
                adapter_input = None
            else:
                adapter_input = source + getattr(self.model, "internal_adapter_" + side)(source)
                before = adapter_input + getattr(self.model, "external_adapter_" + side)(adapter_input)
        self._calibration_before = {
            "side": side, "parameters": [(n, p, p.detach().clone()) for n, p in self._calibration_parameters(side)],
            "before": before.float(), "input": adapter_input, "denom": float(source.float().norm())}

    @torch.no_grad()
    def _finish_calibration(self, optimizer, args, kwargs):
        context = self._calibration_before
        if context is None:
            return
        side = context["side"]
        deltas = [(p, start, p.detach().clone()-start) for _, p, start in context["parameters"]]
        evaluations = []
        def measure(scale):
            for p, start, delta in deltas:
                p.copy_(start + delta * scale)
            with torch.amp.autocast("cuda"):
                if self.policy["calibrate"] == "ln":
                    after = self._adapted_tail(side)
                else:
                    z = context["input"]
                    after = z + getattr(self.model, "external_adapter_" + side)(z)
            value = float((after.float()-context["before"]).norm()) / context["denom"]
            assert math.isfinite(value)
            evaluations.append({"scale": scale, "relative_step": value})
            return value
        target = self.policy["target"]
        low, high = 0., 1.
        observed = measure(high)
        initial_step = observed
        while observed < target and high < 64:
            low, high = high, high * 2
            observed = measure(high)
        if abs(observed-target) > max(.0001, .05*target):
            for _ in range(8):
                middle = (low+high)/2
                value = measure(middle)
                if abs(value-target) <= max(.0001, .05*target):
                    break
                if value < target:
                    low = middle
                else:
                    high = middle
        best = min(evaluations, key=lambda row: abs(row["relative_step"]-target))
        final = measure(best["scale"])
        assert abs(final-target) <= max(.0002, .10*target), evaluations
        name = self.policy["calibrate"] + "_" + side
        group = next(group for group in optimizer.param_groups if group.get("name") == name)
        group["lr"] *= best["scale"]
        record = {"target": target, "initial_relative_step": initial_step,
                  "actual_relative_step": final, "scale": best["scale"], "lr": group["lr"],
                  "evaluations": len(evaluations), "arrival": self.arrivals}
        self.calibrations[side] = record
        self.last["calibration"] = record
        self._calibration_before = None

    def loss_calculation(self, inputs, eps=1e-7):
        output, loss, update = super().loss_calculation(inputs, eps)
        if update and self.policy.get("set_weight"):
            side = self.last_gate
            tokens = self._source_cache[2 if side == "a" else 1]
            with torch.no_grad():
                teacher = self.model.module.forward_decoder(tokens).float().softmax(1)
                mask = candidate_mask(teacher, self.policy["set_mode"], self.set_generator)
                confidence = (1 + (teacher * teacher.clamp_min(1e-12).log()).sum(1)/math.log(self.num_classes)).clamp(0, 1)
            set_loss, conditional = set_objectives(output, mask)
            weights = confidence if self.policy.get("soft_set") else torch.ones_like(confidence)
            loss = loss + self.policy["set_weight"] * (weights * set_loss).mean()
            if self.policy.get("conditional_entropy"):
                loss = loss + self.lambda_ent * (conditional.mean() - self.diagnostic_terms["entropy"])
            self.last.update(set_loss=float(set_loss.detach().mean()),
                             teacher_weight=float(weights.mean()),
                             candidate_size=float(mask.sum(1).float().mean()),
                             conditional_entropy=float(conditional.detach().mean()),
                             loss=float(loss.detach()))
            self.diagnostic_terms.update(set_loss=(weights*set_loss).mean(), total=loss)
        assert torch.isfinite(loss)
        return output, loss, update

    def reset(self):
        super().reset()
        self.calibrations = {}
        self._calibration_before = None
        self._source_cache = None
        self._replay_payload = None
        self.history.clear()
        self.arrivals = 0
        self.encoder_calls = 0
        self.set_generator.manual_seed(self.random_seed)

    def forward_and_adapt(self, inputs):
        before_steps = self.actual_steps
        before_encodes = self.encoder_calls
        arrival = self.arrivals
        output = super().forward_and_adapt(inputs)
        current = self._source_cache
        detail = dict(self.last)
        extra = 0
        if self.policy.get("replay") and detail["routed"]:
            if arrival < 4 and self.history:
                for i in range(2):
                    cached = self.history[-1-i % len(self.history)] if self.policy["replay"] == "history" else current
                    self._replay_payload = tuple(t.to(self.device) if torch.is_tensor(t) else t for t in cached)
                    super().forward_and_adapt(inputs)
                    extra += 1
                self._replay_payload = None
            self.history.append(tuple(t.detach().cpu() if torch.is_tensor(t) else t for t in current))
        self.arrivals += 1
        self.batch_index = self.arrivals
        self._source_cache = current
        self.last = detail
        self.last.update(optimizer_steps=self.actual_steps-before_steps,
                         expected_optimizer_steps=(1+extra) if detail["routed"] else 0,
                         total_optimizer_steps=self.actual_steps, extra_steps=extra,
                         encoder_calls=self.encoder_calls-before_encodes,
                         history_batches=len(self.history), arrival=arrival,
                         cache_MiB=sum(t.numel()*t.element_size() for item in self.history for t in item if torch.is_tensor(t))/2**20,
                         calibration_scales={s: d["scale"] for s, d in self.calibrations.items()})
        return output
