"""Uniform VGGSound AMP initialization; original methods/evaluator stay frozen."""
import argparse
import json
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
            print('AMP_INIT '+json.dumps({'variant':name,'scale':model.scaler.get_scale()}),flush=True)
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
    if Path(sys.argv[0]).name == 'evaluate_phase3.py':
        parser=argparse.ArgumentParser()
        parser.add_argument('run',type=Path);parser.add_argument('--dataset',default='ks50')
        parser.add_argument('--phase',required=True);parser.add_argument('--seed',type=int,default=1)
        parser.add_argument('--variant',choices=evaluator.VARIANTS,required=True)
        args=parser.parse_args()
        evaluator.evaluate(args.run.resolve(),args.dataset,args.phase,args.seed,args.variant)
    else:
        runpy.run_path(sys.argv[0], run_name='__main__')
