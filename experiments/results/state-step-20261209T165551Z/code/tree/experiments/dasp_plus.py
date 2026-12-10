"""P5: fallback routing and bilateral calibrated LN with task-specific plastic LR."""
import math

import torch
from torch.nn import functional as F

from dasp_next import NextDASP
from dasp_phase3 import Phase3DASP
from methods.dasp import calculate_redundancy_with_filter
from phase3_data import quadrant


def policy_for(name, dataset):
    modality_lrs = {'a': 1, 'v': 4 if dataset == 'ks50' else 1}
    shared = {'absolute': True, 'both_mode': 'bilateral', 'fallback': True, 'plastic_lr': 4}
    variants = {
        'fallback_lr4': shared,
        'fallback_soft_legacy_lr4': {**shared, 'soft_dual': True},
        'fallback_soft_entropy_lr4': {**shared, 'soft_dual': True, 'entropy_only': True},
        'fallback_modality_lr': {**shared, 'plastic_lrs': modality_lrs},
        'plus': {**shared, 'plastic_lrs': modality_lrs, 'ln_layers': 4,
                 'calibrate': 'ln', 'target': .03},
        'plus_entropy': {**shared, 'plastic_lrs': modality_lrs, 'ln_layers': 4,
                         'calibrate': 'ln', 'target': .03, 'soft_dual': True,
                         'entropy_only': True},
    }
    return dict(variants[name])


NAMES = ['fallback_lr4', 'fallback_soft_legacy_lr4', 'fallback_soft_entropy_lr4',
         'fallback_modality_lr', 'plus', 'plus_entropy']


def route_from_redundancy(ra, rv, thresholds, delta, fallback=True):
    state = quadrant(ra, rv, thresholds)
    if state == 'both':
        return state, 'both'
    if state in ('audio', 'video') and (fallback or abs(ra - rv) > delta):
        return state, 'a' if state == 'audio' else 'v'
    if fallback and abs(ra - rv) > delta:
        return state, 'a' if ra > rv else 'v'
    return state, None


def entropy_and_marginal(output, classes, soft=False, entropy_only=False, eps=1e-7):
    entropy = -(output.softmax(1) * output.log_softmax(1)).sum(1)
    probabilities = output.softmax(1).clamp(eps, 1-eps)
    weights = None
    if soft:
        p = probabilities.detach().float()
        weights = (1 + (p * p.log()).sum(1) / math.log(classes)).clamp_min(1e-3)
        weights /= weights.sum()
        entropy = (entropy.float() * weights).sum()
        marginal = (probabilities.float() * weights[:, None]).sum(0) if not entropy_only else probabilities.mean(0)
    else:
        entropy, marginal = entropy.mean(), probabilities.mean(0)
    return entropy, marginal, weights


class PlusDASP(Phase3DASP):
    def _audit_gradients(self, optimizer, args, kwargs):
        sides = ('a', 'v') if self.last_gate == 'both' else (self.last_gate,)
        norms = {}
        for name, p in self.model.named_parameters():
            if p.grad is None:
                continue
            family = next((prefix for prefix in self.allowed_gradients if name.startswith(prefix)), None)
            if name in self.ln_names and any(name.startswith('module.blocks_' + s + '.') for s in sides):
                family = 'ln_' + name.split('.')[1][-1]
            assert family is not None, name
            assert torch.isfinite(p.grad).all(), name
            norms[family] = norms.get(family, 0.) + float(p.grad.float().square().sum())
        for side in sides:
            assert norms.get('external_adapter_' + side, 0.) > 0, (side, norms)
            if self.source_ln:
                assert norms.get('ln_' + side, 0.) > 0, (side, norms)
        self.last['gradient_norms'] = {k: v**.5 for k, v in norms.items()}

    @torch.no_grad()
    def _prepare_calibration(self, optimizer, args, kwargs):
        self._side_calibration_contexts = []
        if not self.policy.get('calibrate'):
            return
        route = self.last_gate
        sides = ('a', 'v') if route == 'both' else (route,)
        try:
            for side in sides:
                self.last_gate = side
                NextDASP._prepare_calibration(self, optimizer, args, kwargs)
                if self._calibration_before is not None:
                    self._side_calibration_contexts.append(self._calibration_before)
        finally:
            self.last_gate = route
            self._calibration_before = None

    @torch.no_grad()
    def _finish_calibration(self, optimizer, args, kwargs):
        records = {}
        for context in self._side_calibration_contexts:
            self._calibration_before = context
            NextDASP._finish_calibration(self, optimizer, args, kwargs)
            records[context['side']] = dict(self.calibrations[context['side']])
        self._side_calibration_contexts = []
        if records:
            self.last['calibration_by_side'] = records

    def reset(self):
        super().reset()
        self._side_calibration_contexts = []

    def loss_calculation(self, inputs, eps=1e-7):
        _, za, zv, ha, hv = self.source_forward(inputs)
        ra, rv = calculate_redundancy_with_filter(ha, hv)
        state, route = route_from_redundancy(ra, rv, self.thresholds, self.delta,
                                           self.policy.get('fallback', False))
        self.last_gate = route
        self.allowed_gradients = set()
        self.last = {'r_audio': ra, 'r_video': rv, 'quadrant': state, 'gate': route,
                     'routed': route is not None, 'batch_index': self.batch_index,
                     'relative_fallback': state == 'clean' and route is not None}
        self._pending = None
        tokens = {'a': za, 'v': zv}
        kl = za.new_zeros(())
        sides = ('a', 'v') if route == 'both' else (route,) if route else ()
        for side in sides:
            x = self._adapted_tail(side) if self.source_ln else tokens[side]
            # Preserve the encoder identity gradient while freezing the stable residual.
            with torch.no_grad():
                residual = getattr(self.model, 'internal_adapter_' + side)(x)
            x = x + residual
            tokens[side] = x + getattr(self.model, 'external_adapter_' + side)(x)
            self.allowed_gradients.add('external_adapter_' + side)
        if route in ('a', 'v'):
            good = 'v' if route == 'a' else 'a'
            reference = self.model.module.forward_decoder(tokens[good])
            tokens[good] = tokens[good] + getattr(self.model, 'internal_adapter_' + good)(tokens[good])
            stable = self.model.module.forward_decoder(tokens[good])
            kl = F.kl_div(F.log_softmax(stable, 1), F.softmax(reference, 1), reduction='batchmean')
            self.allowed_gradients.add('internal_adapter_' + good)
        output = self.model.module.forward_decoder(torch.cat((tokens['a'], tokens['v']), 1))
        entropy, marginal, weights = entropy_and_marginal(
            output, self.num_classes, state == 'both' and self.policy.get('soft_dual', False),
            self.policy.get('entropy_only', False), eps)
        diversity = (marginal * marginal.log()).sum()
        loss = diversity + self.lambda_ent * entropy + self.lambda_kl * kl
        assert torch.isfinite(output).all() and torch.isfinite(loss)
        self.last.update(loss=float(loss.detach()), entropy=float(entropy.detach()),
                         diversity=float(diversity.detach()), kl=float(kl.detach()),
                         effective_samples=float(1/weights.square().sum()) if weights is not None else len(output))
        return output, loss, route is not None
