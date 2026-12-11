"""P5 follow-up: change external learning rates only in the observed both state."""
import statistics

from dasp_plus import PlusDASP, policy_for as plus_policy


NAMES = ('size_plus', 'state_plus', 'state_no_ln', 'fixed_a4')


def full_batch_thresholds(calibration):
    rows = [r for r in calibration['calibration']['64']['batches'] if r['n'] == 64]
    assert len(rows) == 19
    return {side: max(max(r[side] for r in rows) + .05,
                     statistics.mean(r[side] for r in rows) + 6 * statistics.pstdev(r[side] for r in rows))
            for side in ('audio', 'video')}


def policy_for(name, dataset, calibration):
    assert name in NAMES and dataset in ('ks50', 'vggsound')
    policy = plus_policy('fallback_modality_lr' if name == 'state_no_ln' else 'plus', dataset)
    if dataset == 'vggsound':
        policy['full_batch_thresholds'] = full_batch_thresholds(calibration)
    if name in ('state_plus', 'state_no_ln'):
        policy['both_plastic_lrs'] = {'a': 4, 'v': 1} if dataset == 'vggsound' else {'a': 1, 'v': 4}
    if name == 'fixed_a4':
        assert dataset == 'vggsound'
        policy['plastic_lrs'] = {'a': 4, 'v': 1}
    return policy


class StateDASP(PlusDASP):
    def __init__(self, cfg, model, policy, thresholds):
        self.partial_thresholds = dict(thresholds)
        super().__init__(cfg, model, policy, thresholds)

    def loss_calculation(self, inputs, eps=1e-7):
        n = len(inputs[0])
        self.thresholds = (self.policy['full_batch_thresholds']
                           if n == 64 and 'full_batch_thresholds' in self.policy else self.partial_thresholds)
        result = super().loss_calculation(inputs, eps)
        # The route comes only from immutable source features. Changing LR here
        # affects the imminent update; the current prediction has already been computed.
        both = self.last['quadrant'] == 'both' and 'both_plastic_lrs' in self.policy
        multipliers = self.policy['both_plastic_lrs'] if both else self.policy['plastic_lrs']
        applied = {}
        for group in self.optimizer.param_groups:
            if group.get('name', '').startswith('external_'):
                side = group['name'][-1]
                group['lr'] = float(self.cfg.OPTIM.LR) * multipliers[side]
                applied[side] = group['lr']
        assert set(applied) == {'a', 'v'}
        self.last.update(external_lrs=applied, state_lr_branch='both' if both else 'default',
                         thresholds_used=dict(self.thresholds), threshold_batch_size=n)
        return result

    def _audit_gradients(self, optimizer, args, kwargs):
        super()._audit_gradients(optimizer, args, kwargs)
        for group in optimizer.param_groups:
            if group.get('name', '').startswith('external_'):
                assert group['lr'] == self.last['external_lrs'][group['name'][-1]]

    def reset(self):
        super().reset()
        self.thresholds = dict(self.partial_thresholds)
