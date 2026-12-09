"""Four-state dual adaptation, causal plastic resets, and one LN/LR closure matrix."""
import math
import numpy as np
import torch
from torch.nn import functional as F

from dasp_next import NextDASP
from methods.dasp import calculate_redundancy_with_filter
from phase3_data import quadrant

DUAL_VARIANTS = {
    'source': {'family': 'reference'}, 'baseline': {'family': 'reference'},
    'plastic_lr4': {'family': 'reference', 'plastic_lr': 4}, 'pta': {'family': 'reference'},
    'quadrant_kl_lr1': {'absolute': True, 'both_mode': 'asymmetric', 'keep_kl': True, 'plastic_lr': 1},
    'quadrant_nokl_lr1': {'absolute': True, 'both_mode': 'asymmetric', 'keep_kl': False, 'plastic_lr': 1},
    'dual_lr1': {'absolute': True, 'both_mode': 'bilateral', 'plastic_lr': 1},
    'dual_lr4': {'absolute': True, 'both_mode': 'bilateral', 'plastic_lr': 4},
    'dual_soft_lr4': {'absolute': True, 'both_mode': 'bilateral', 'plastic_lr': 4, 'soft_dual': True},
}
SHIFT_VARIANTS = {
    'shift_observer_lr4': {'plastic_lr': 4, 'shift': 'observe'},
    'shift_reset_lr4': {'plastic_lr': 4, 'shift': 'detect', 'decay': .25},
    'periodic_reset_lr4': {'plastic_lr': 4, 'shift': 'periodic', 'decay': .25},
}
CLOSURE_VARIANTS = {
    'ln4_p3_ext1': {'ln_layers': 4, 'calibrate': 'ln', 'target': .03, 'plastic_lr': 1},
    'ln4_p3_ext4': {'ln_layers': 4, 'calibrate': 'ln', 'target': .03, 'plastic_lr': 4},
    'ln4_p3_modality_lr': {'ln_layers': 4, 'calibrate': 'ln', 'target': .03, 'plastic_lr': 1,
                         'plastic_lrs': {'a': 1, 'v': 4}},
}
VARIANTS = {**DUAL_VARIANTS, **SHIFT_VARIANTS, **CLOSURE_VARIANTS}


class Phase3DASP(NextDASP):
    def __init__(self, cfg, model, policy, thresholds):
        self.thresholds = dict(thresholds)
        self.allowed_gradients = set()
        self.shift_memory = {}
        super().__init__(cfg, model, policy)
        self.num_classes = 50 if cfg.CORRUPTION.DATASET == 'ks50' else 309

    def setup_optimizer(self):
        optimizer = super().setup_optimizer()
        for group in optimizer.param_groups:
            if group.get('name', '').startswith('external_') and self.policy.get('plastic_lrs'):
                side = group['name'][-1]
                group['lr'] = self.cfg.OPTIM.LR * self.policy['plastic_lrs'][side]
        return optimizer

    def reset(self):
        super().reset()
        self.shift_memory = {}
        self.allowed_gradients = set()

    def _audit_gradients(self, optimizer, args, kwargs):
        if not self.policy.get('absolute'):
            return super()._audit_gradients(optimizer, args, kwargs)
        norms = {}
        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            family = next((prefix for prefix in self.allowed_gradients if name.startswith(prefix)), None)
            assert family is not None, name
            assert torch.isfinite(p.grad).all(), name
            norms[family] = norms.get(family, 0.) + float(p.grad.float().square().sum())
        for prefix in self.allowed_gradients:
            if prefix.startswith('external'):
                assert norms.get(prefix, 0.) > 0, (self.last, prefix)
        self.last['gradient_norms'] = {k: v**.5 for k, v in norms.items()}

    def loss_calculation(self, inputs, eps=1e-7):
        if not self.policy.get('absolute'):
            return super().loss_calculation(inputs, eps)
        _, za, zv, ha, hv = self.source_forward(inputs)
        ra, rv = calculate_redundancy_with_filter(ha, hv)
        state = quadrant(ra, rv, self.thresholds)
        route = None
        if state == 'both':
            route = 'both' if self.policy['both_mode'] == 'bilateral' else ('a' if ra > rv else 'v')
        elif state in ('audio', 'video') and abs(ra - rv) > self.delta:
            route = 'a' if state == 'audio' else 'v'
        self.last_gate = route
        self.allowed_gradients = set()
        self.last = {'r_audio': ra, 'r_video': rv, 'quadrant': state, 'gate': route,
                     'routed': route is not None, 'batch_index': self.batch_index}
        self._pending = None
        tokens = {'a': za, 'v': zv}
        kl = za.new_zeros(())
        if route == 'both':
            for side in ('a', 'v'):
                with torch.no_grad():
                    x = tokens[side] + getattr(self.model, 'internal_adapter_' + side)(tokens[side])
                tokens[side] = x + getattr(self.model, 'external_adapter_' + side)(x)
                self.allowed_gradients.add('external_adapter_' + side)
        elif route is not None:
            good = 'v' if route == 'a' else 'a'
            with torch.no_grad():
                x = tokens[route] + getattr(self.model, 'internal_adapter_' + route)(tokens[route])
            tokens[route] = x + getattr(self.model, 'external_adapter_' + route)(x)
            reference = self.model.module.forward_decoder(tokens[good])
            tokens[good] = tokens[good] + getattr(self.model, 'internal_adapter_' + good)(tokens[good])
            stable = self.model.module.forward_decoder(tokens[good])
            if state != 'both' or self.policy.get('keep_kl'):
                kl = F.kl_div(F.log_softmax(stable, 1), F.softmax(reference, 1), reduction='batchmean')
            self.allowed_gradients.update(('external_adapter_' + route, 'internal_adapter_' + good))
        output = self.model.module.forward_decoder(torch.cat((tokens['a'], tokens['v']), 1))
        sample_entropy = self.softmax_entropy(output)
        probabilities = output.softmax(1).clamp(eps, 1-eps)
        weights = None
        if state == 'both' and self.policy.get('soft_dual'):
            p = probabilities.detach().float()
            weights = (1 + (p * p.log()).sum(1) / math.log(self.num_classes)).clamp_min(1e-3)
            weights = weights / weights.sum()
            entropy = (sample_entropy.float() * weights).sum()
            marginal = (probabilities.float() * weights[:, None]).sum(0)
        else:
            entropy = sample_entropy.mean()
            marginal = probabilities.mean(0)
        diversity = (marginal * marginal.log()).sum()
        loss = diversity + self.lambda_ent * entropy + self.lambda_kl * kl
        assert torch.isfinite(output).all() and torch.isfinite(loss)
        self.last.update(loss=float(loss.detach()), entropy=float(entropy.detach()),
                         diversity=float(diversity.detach()), kl=float(kl.detach()),
                         effective_samples=float(1 / weights.square().sum()) if weights is not None else len(output))
        return output, loss, route is not None

    def _detect_shift(self):
        side = self.last_gate
        if side not in ('a', 'v'):
            return None
        # Statistics run on CPU, using only the frozen-source features already computed.
        h = self._source_cache[3 if side == 'a' else 4].detach().float().cpu().numpy()
        mean = h.mean(0)
        redundancy = self.last['r_audio' if side == 'a' else 'r_video']
        memory = self.shift_memory.get(side)
        distance = jump = 0.
        detected = False
        if memory is not None:
            distance = 1 - float(np.dot(mean, memory['mean']) / max(1e-12, np.linalg.norm(mean) * np.linalg.norm(memory['mean'])))
            jump = abs(redundancy - memory['r'])
            detected = memory['seen'] >= 2 and self.arrivals - memory['last_event'] >= 4 and (jump > .06 or distance > .10)
        else:
            memory = {'mean': mean.copy(), 'r': redundancy, 'seen': 0, 'last_event': self.arrivals}
        if detected:
            memory.update(mean=mean.copy(), r=redundancy, last_event=self.arrivals)
        else:
            memory['mean'] = .8 * memory['mean'] + .2 * mean
            memory['r'] = .8 * memory['r'] + .2 * redundancy
        memory['seen'] += 1
        self.shift_memory[side] = memory
        self.last['shift_score'] = {'side': side, 'redundancy_jump': jump, 'centroid_cosine_distance': distance,
                                    'detected': detected, 'seen': memory['seen']}
        if self.policy['shift'] == 'periodic':
            return side if self.arrivals % 8 == 0 else None
        return side if detected and self.policy['shift'] == 'detect' else None

    def forward_and_adapt(self, inputs):
        output = super().forward_and_adapt(inputs)
        if self.policy.get('shift'):
            side = self._detect_shift()
            if side is not None:
                before = after = 0.
                with torch.no_grad():
                    for p in getattr(self.model, 'external_adapter_' + side).parameters():
                        before += float(p.float().square().sum())
                        p.mul_(self.policy['decay'])
                        after += float(p.float().square().sum())
                        self.optimizer.state.pop(p, None)
                self.last['plastic_reset'] = {'side': side, 'decay': self.policy['decay'],
                    'before_norm': before**.5, 'after_norm': after**.5,
                    'timing': 'after current prediction and optimizer update; next batch sees reset',
                    'optimizer_moments_cleared': True}
        return output
