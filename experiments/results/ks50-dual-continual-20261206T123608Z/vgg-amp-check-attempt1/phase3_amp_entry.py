"""Uniform VGGSound AMP initialization; original methods/evaluator stay frozen."""
import runpy
import sys
from pathlib import Path

import torch
import evaluate_phase3 as evaluator

POLICY = {'dataset': 'vggsound', 'autocast': 'original fp16', 'grad_scaler_initial_scale': 4096,
          'growth_factor': 2.0, 'backoff_factor': 0.5, 'growth_interval': 2000,
          'reason': 'Default 65536 overflows on the first VGGSound audio-Gaussian batch; retain all planned updates.'}


def install():
    original_make = evaluator.make_model
    original_write = evaluator.data.write_json

    def make_model(dataset, seed, name, run):
        cfg, model = original_make(dataset, seed, name, run)
        if dataset == 'vggsound' and model.scaler is not None:
            model.scaler = torch.amp.GradScaler('cuda', init_scale=4096)
        return cfg, model

    def write(path, value):
        if isinstance(value, dict) and value.get('dataset') == 'vggsound' and 'rows' in value:
            value['numeric_policy'] = POLICY
            value['numeric_wrapper_sha256'] = evaluator.data.digest(__file__)
        original_write(path, value)

    evaluator.make_model = make_model
    evaluator.data.write_json = write


if __name__ == '__main__':
    install()
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
