"""Reuse the audited prequential evaluator with isolated P5 policies."""
import argparse
import json
from pathlib import Path

import torch
import phase3_data as data
import evaluate_phase3 as evaluator
from dasp_plus import NAMES, PlusDASP, policy_for
from models.model import get_model

REFERENCES = ['source', 'baseline', 'plastic_lr4', 'pta', 'dual_lr4', 'ln4_p3_modality_lr']
ALL_NAMES = REFERENCES + NAMES


def install(dataset):
    original_make = evaluator.make_model
    original_conditions = evaluator.conditions
    original_write = data.write_json
    evaluator.VARIANTS.update({name: policy_for(name, dataset) for name in NAMES})

    def make_model(dataset, seed, name, run):
        if name in NAMES:
            data.seed_all(seed)
            cfg = data.settings(dataset, seed)
            backbone = get_model(cfg, 50 if dataset == 'ks50' else 309, 'cuda')
            thresholds = json.loads((run / ('thresholds-' + dataset + '.json')).read_text())['thresholds']['64']
            model = PlusDASP(cfg, backbone, policy_for(name, dataset), thresholds).cuda().eval()
        else:
            cfg, model = original_make(dataset, seed, name, run)
        if dataset == 'vggsound' and model.scaler is not None:
            model.scaler = torch.amp.GradScaler('cuda', init_scale=4096)
        return cfg, model

    def conditions(phase, cfg):
        if phase in ('p5_dev', 'p5_confirm'):
            return [[key] for key in data.CONDITIONS], 'dev' if phase == 'p5_dev' else 'holdout'
        return original_conditions(phase, cfg)

    def write(path, value):
        if isinstance(value, dict) and 'rows' in value and 'variant' in value:
            value['p5_method_sha256'] = data.digest(data.ROOT / 'experiments/dasp_plus.py')
            value['p5_evaluator_sha256'] = data.digest(__file__)
            value['numeric_policy'] = {'autocast': 'fp16', 'initial_scale': 4096 if dataset == 'vggsound' else 65536}
        original_write(path, value)

    evaluator.make_model, evaluator.conditions, data.write_json = make_model, conditions, write


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--dataset', choices=['ks50', 'vggsound'], required=True)
    p.add_argument('--phase', choices=['p5_dev', 'p5_confirm'], required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--variant', choices=ALL_NAMES, required=True)
    a = p.parse_args()
    install(a.dataset)
    evaluator.evaluate(a.run.resolve(), a.dataset, a.phase, a.seed, a.variant)
