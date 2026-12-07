"""Independent A1/A3 pilot; adaptation accepts only audio and video tensors."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from methods.dasp import DASP, calculate_redundancy_with_filter


VARIANTS = {
    "baseline": {},
    "control": {},
    "plastic_lr4": {"plastic_lr": 4},
    "bias_lr4": {"plastic_lr": 4, "bias": True},
    "ln4_lr4": {"plastic_lr": 4, "ln_layers": 4},
    "ln4_bias_lr4": {"plastic_lr": 4, "ln_layers": 4, "bias": True},
    "queue256_lr4": {"plastic_lr": 4, "queue": 256, "normalize_queue_grad": True},
    "queue256_raw_lr4": {"plastic_lr": 4, "queue": 256},
    "div_quarter_lr4": {"plastic_lr": 4, "div_scale_capacity": 256},
}


class MarginalQueue:
    """Q total entries, including the current batch; history has no gradient."""
    def __init__(self, capacity, classes, device):
        self.capacity = capacity
        self.values = torch.full((capacity, classes), 1 / classes, device=device)
        self.real_count = 0

    def marginal(self, probabilities, normalize_gradient=False):
        current = probabilities.float()
        batch = len(current)
        if batch > self.capacity:
            raise ValueError("Current batch exceeds the queue capacity")
        history = self.values[batch:]
        mixed = (history.sum(0) + current.sum(0)) / self.capacity
        if normalize_gradient:
            mean = current.mean(0)
            mixed = mean + (mixed - mean).detach()
        return mixed

    def append(self, probabilities):
        current = probabilities.detach().float()
        self.values = torch.cat((self.values[len(current):], current), 0)
        self.real_count = min(self.capacity, self.real_count + len(current))


class RoadmapDASP(DASP):
    def __init__(self, cfg, model, policy, num_classes=50):
        self.policy = dict(policy)
        self.ln_names = set()
        self.last = {}
        self.last_gate = None
        self.queue = None
        self.actual_steps = 0
        self.batch_index = 0
        self._capture_source = False
        self._prefixes = {}
        self._pending = None
        self.diagnostic_terms = {}
        super().__init__(cfg, model, num_classes)
        # These tensors belong to the immutable reset snapshot, not live LN.
        self.source_ln = {
            name.removeprefix("module."): self.model_states[0][name]
            for name in self.ln_names
        }
        self._prefix_hooks = []
        if self.policy.get("ln_layers"):
            for side in ("a", "v"):
                blocks = getattr(self.model.module, "blocks_" + side)
                first = len(blocks) - self.policy["ln_layers"]

                def capture(module, inputs, side=side):
                    if self._capture_source:
                        self._prefixes[side] = inputs[0].detach()

                self._prefix_hooks.append(blocks[first].register_forward_pre_hook(capture))
        self.optimizer.register_step_pre_hook(self._audit_gradients)
        self.optimizer.register_step_post_hook(self._record_step)

    def configure_model(self):
        super().configure_model()
        if self.policy.get("bias"):
            for side in ("a", "v"):
                adapter = getattr(self.model, "external_adapter_" + side)
                adapter.bias = nn.Parameter(torch.zeros_like(adapter.weight[:, 0]))
        depth = self.policy.get("ln_layers", 0)
        if depth:
            for side in ("a", "v"):
                blocks = getattr(self.model.module, "blocks_" + side)
                assert 0 < depth <= len(blocks)
                for index in range(len(blocks) - depth, len(blocks)):
                    for norm_name in ("norm1", "norm2"):
                        norm = getattr(blocks[index], norm_name)
                        norm.requires_grad_(True)
                        for field, _ in norm.named_parameters():
                            self.ln_names.add(f"module.blocks_{side}.{index}.{norm_name}.{field}")

    def collect_params(self):
        named = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        assert all("adapter" in name or name in self.ln_names for name, _ in named)
        return [p for _, p in named], [name for name, _ in named]

    def setup_optimizer(self):
        assert self.cfg.OPTIM.METHOD == "Adam"
        if not self.policy:
            return super().setup_optimizer()
        groups = []
        for kind in ("external", "internal", "ln"):
            for side in ("a", "v"):
                named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad and (
                    n.startswith(f"{kind}_adapter_{side}") if kind != "ln" else
                    n in self.ln_names and n.startswith(f"module.blocks_{side}."))]
                if named:
                    multiplier = self.policy.get("plastic_lr", 1) if kind == "external" else 1
                    groups.append({"params": [p for _, p in named],
                                   "lr": self.cfg.OPTIM.LR * multiplier,
                                   "name": f"{kind}_{side}"})
        assert sum(len(g["params"]) for g in groups) == len(self.params)
        return torch.optim.Adam(groups, betas=(self.cfg.OPTIM.BETA, 0.999),
                                weight_decay=self.cfg.OPTIM.WD)

    def _record_step(self, optimizer, args, kwargs):
        self.actual_steps += 1

    def _audit_gradients(self, optimizer, args, kwargs):
        gate = self.last_gate
        reliable = "v" if gate == "a" else "a"
        norms = {"plastic": 0., "stable": 0., "encoder_ln": 0.}
        for name, parameter in self.model.named_parameters():
            if parameter.grad is None:
                continue
            if name.startswith(f"external_adapter_{gate}"):
                group = "plastic"
            elif name.startswith(f"internal_adapter_{reliable}"):
                group = "stable"
            elif name in self.ln_names and name.startswith(f"module.blocks_{gate}."):
                group = "encoder_ln"
            else:
                raise AssertionError(f"Unexpected gradient: {name}")
            assert torch.isfinite(parameter.grad).all(), name
            norms[group] += float(parameter.grad.float().square().sum())
        assert norms["plastic"] > 0
        if self.policy.get("ln_layers"):
            assert norms["encoder_ln"] > 0, "LN gradient path is disconnected"
        self.last["gradient_norms"] = {k: v ** .5 for k, v in norms.items()}

    def reset(self):
        super().reset()
        self.optimizer.zero_grad(set_to_none=True)
        self.queue = None
        self.actual_steps = 0
        self.batch_index = 0
        self.performed_updates = 0
        self.last = {}
        self.last_gate = None
        self._prefixes = {}
        self._pending = None
        self.diagnostic_terms = {}

    @torch.no_grad()
    def source_forward(self, inputs):
        self._capture_source = True
        try:
            if self.source_ln:
                return functional_call(self.model.module, self.source_ln, (*inputs, "tta"))
            return self.model.module(*inputs, "tta")
        finally:
            self._capture_source = False

    def _adapted_tail(self, side):
        blocks = getattr(self.model.module, "blocks_" + side)
        tokens = self._prefixes[side]
        for block in list(blocks)[-self.policy["ln_layers"]:]:
            tokens = checkpoint(block, tokens, use_reentrant=False)
        return tokens

    def loss_calculation(self, inputs, eps=1e-7):
        _, za, zv, ha, hv = self.source_forward(inputs)
        ra, rv = calculate_redundancy_with_filter(ha, hv)
        update = abs(ra - rv) > self.delta
        self.last_gate = ("a" if ra > rv else "v") if update else None
        self.last = {"r_audio": ra, "r_video": rv, "gate": self.last_gate,
                     "routed": update, "batch_index": self.batch_index,
                     "queue_real_before": self.queue.real_count if self.queue else 0}
        self._pending = None
        kl = za.new_zeros(())
        if update:
            gate = self.last_gate
            reliable = "v" if gate == "a" else "a"
            tokens = {"a": za, "v": zv}
            bad = self._adapted_tail(gate) if self.source_ln else tokens[gate]
            # Keep the LN identity gradient and freeze the damaged stable residual.
            with torch.no_grad():
                residual = getattr(self.model, f"internal_adapter_{gate}")(bad)
            bad = bad + residual
            bad = bad + getattr(self.model, f"external_adapter_{gate}")(bad)
            reference = self.model.module.forward_decoder(tokens[reliable])
            good = tokens[reliable] + getattr(self.model, f"internal_adapter_{reliable}")(tokens[reliable])
            stable_logits = self.model.module.forward_decoder(good)
            kl = F.kl_div(F.log_softmax(stable_logits, 1), F.softmax(reference, 1),
                          reduction="batchmean")
            tokens[gate], tokens[reliable] = bad, good
            za, zv = tokens["a"], tokens["v"]
        outputs = self.model.module.forward_decoder(torch.cat((za, zv), 1))
        ent = self.softmax_entropy(outputs).mean()
        probabilities = outputs.softmax(1).clamp(eps, 1-eps)
        marginal = probabilities.mean(0)
        if update and self.policy.get("queue"):
            if self.queue is None:
                self.queue = MarginalQueue(self.policy["queue"], self.num_classes, outputs.device)
            marginal = self.queue.marginal(probabilities, self.policy.get("normalize_queue_grad", False))
            self._pending = probabilities.detach()
        div = (marginal * marginal.log()).sum()
        if self.policy.get("div_scale_capacity"):
            div = div * (len(outputs) / self.policy["div_scale_capacity"])
        loss = div + self.lambda_ent * ent + self.lambda_kl * kl
        assert torch.isfinite(outputs).all() and torch.isfinite(loss)
        self.diagnostic_terms = {"entropy": ent, "diversity": div, "kl": kl, "total": loss}
        self.last.update(loss=float(loss.detach()), entropy=float(ent.detach()),
                         diversity=float(div.detach()), kl=float(kl.detach()))
        return outputs, loss, update

    @torch.enable_grad()
    def forward_and_adapt(self, inputs):
        steps_before = self.actual_steps
        context = torch.amp.autocast("cuda") if self.mixed_precision and self.device == "cuda" else nullcontext()
        with context:
            outputs, loss, update = self.loss_calculation(inputs)
        predictions = outputs.detach().clone()
        if update:
            if self.mixed_precision and self.device == "cuda":
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        actual = self.actual_steps - steps_before
        if actual and self._pending is not None:
            self.queue.append(self._pending)
        self.last.update(optimizer_steps=actual, updated=bool(actual),
                         total_optimizer_steps=self.actual_steps,
                         amp_scale=float(self.scaler.get_scale()) if self.scaler else None)
        self.batch_index += 1
        self._pending = None
        self._prefixes = {}
        self.diagnostic_terms = {}
        return predictions
