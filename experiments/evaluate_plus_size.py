"""Batch-size-matched clean calibration, isolated from frozen P5 implementations."""
import argparse
import json
from pathlib import Path
import statistics

import phase3_data as data
import evaluate_plus as wrapper
from dasp_plus import PlusDASP

MATCHED = {'size_lr4': 'fallback_lr4', 'size_plus': 'plus'}


def install(run):
    calibration = json.loads((run / 'thresholds-vggsound.json').read_text())
    full = [r for r in calibration['calibration']['64']['batches'] if r['n'] == 64]
    assert len(full) == 19
    thresholds = {}
    for side in ('audio', 'video'):
        values = [r[side] for r in full]
        thresholds[side] = max(max(values) + .05, statistics.mean(values) + 6*statistics.pstdev(values))

    class SizeMatchedDASP(PlusDASP):
        def __init__(self, cfg, model, policy, original_thresholds):
            self.partial_thresholds = dict(original_thresholds)
            super().__init__(cfg, model, policy, original_thresholds)

        def loss_calculation(self, inputs, eps=1e-7):
            batch_size = len(inputs[0])
            self.thresholds = thresholds if batch_size == 64 else self.partial_thresholds
            result = super().loss_calculation(inputs, eps)
            self.last['thresholds_used'] = dict(self.thresholds)
            self.last['threshold_batch_size'] = batch_size
            return result

    original_policy = wrapper.policy_for

    def policy_for(name, dataset):
        if name in MATCHED:
            assert dataset == 'vggsound'
            return {**original_policy(MATCHED[name], dataset), 'threshold_rule': 'full_clean_batches'}
        return original_policy(name, dataset)

    wrapper.NAMES = [*wrapper.NAMES, *MATCHED]
    wrapper.policy_for = policy_for
    wrapper.PlusDASP = SizeMatchedDASP
    wrapper.install('vggsound')
    original_write = data.write_json

    def write(path, value):
        if isinstance(value, dict) and 'rows' in value and 'variant' in value:
            value['size_wrapper_sha256'] = data.digest(__file__)
            value['full_batch_thresholds'] = thresholds
        original_write(path, value)

    data.write_json = write


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--phase', choices=['p5_dev', 'p5_confirm'], required=True)
    p.add_argument('--variant', choices=MATCHED, required=True)
    a = p.parse_args()
    install(a.run)
    wrapper.evaluator.evaluate(a.run.resolve(), 'vggsound', a.phase, 1, a.variant)
