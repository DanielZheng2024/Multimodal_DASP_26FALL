"""Isolated VGG LR supplement; reuse frozen P5 methods and scoring."""
import argparse
from pathlib import Path

import phase3_data as data
import evaluate_plus as wrapper

NAMES = ['fallback_a4v1', 'plus_a4v1']


def install():
    original_policy = wrapper.policy_for

    def policy_for(name, dataset):
        if name not in NAMES:
            return original_policy(name, dataset)
        assert dataset == 'vggsound'
        policy = original_policy('plus' if name == 'plus_a4v1' else 'fallback_modality_lr', dataset)
        policy['plastic_lrs'] = {'a': 4, 'v': 1}
        return policy

    wrapper.NAMES = [*wrapper.NAMES, *NAMES]
    wrapper.policy_for = policy_for
    wrapper.install('vggsound')
    original_write = data.write_json

    def write(path, value):
        if isinstance(value, dict) and 'rows' in value and 'variant' in value:
            value['vgg_lr_wrapper_sha256'] = data.digest(__file__)
        original_write(path, value)

    data.write_json = write


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--phase', choices=['p5_dev', 'p5_confirm'], required=True)
    p.add_argument('--variant', choices=NAMES, required=True)
    a = p.parse_args()
    install()
    wrapper.evaluator.evaluate(a.run.resolve(), 'vggsound', a.phase, 1, a.variant)
