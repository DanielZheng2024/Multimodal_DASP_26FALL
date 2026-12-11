"""Frozen evaluator adapter for state-specific LR and predeclared severity checks."""
import argparse
import json
from pathlib import Path

import torch
import phase3_data as data
import evaluate_phase3 as evaluator
from dasp_state import NAMES, StateDASP, policy_for
from models.model import get_model

REFERENCE_MAKE = evaluator.make_model
REFERENCES = ('baseline', 'dual_lr4')


def make_model(dataset, seed, name, run):
    if name in NAMES:
        data.seed_all(seed)
        cfg = data.settings(dataset, seed)
        calibration = json.loads((run / f'thresholds-{dataset}.json').read_text())
        policy = policy_for(name, dataset, calibration)
        backbone = get_model(cfg, 50 if dataset == 'ks50' else 309, 'cuda')
        model = StateDASP(cfg, backbone, policy, calibration['thresholds']['64']).cuda().eval()
    else:
        cfg, model = REFERENCE_MAKE(dataset, seed, name, run)
    if dataset == 'vggsound' and model.scaler is not None:
        model.scaler = torch.amp.GradScaler('cuda', init_scale=4096)
    return cfg, model


def install(run, dataset, severity):
    calibration = json.loads((run / f'thresholds-{dataset}.json').read_text())
    for name in NAMES:
        if name == 'fixed_a4' and dataset != 'vggsound':
            continue
        evaluator.VARIANTS[name] = policy_for(name, dataset, calibration)
    original_loader, original_write = data.loader, data.write_json

    def conditions(phase, cfg):
        assert phase in ('state_dev_s5', 'state_confirm_s5', 'state_expand_s3', 'state_expand_s4')
        assert phase.endswith(f's{severity}')
        return [[key] for key in data.CONDITIONS], 'dev' if phase == 'state_dev_s5' else 'holdout'

    def loader(dataset, condition, ignored_severity=5, split='dev', seed=1, batch=64):
        return original_loader(dataset, condition, severity, split, seed, batch)

    def write(path, value):
        if isinstance(value, dict) and 'rows' in value and 'variant' in value:
            value.update(state_method_sha256=data.digest(data.ROOT / 'experiments/dasp_state.py'),
                         state_evaluator_sha256=data.digest(__file__), severity=severity,
                         numeric_policy={'autocast': 'fp16', 'initial_scale': 4096 if dataset == 'vggsound' else 65536})
        original_write(path, value)

    evaluator.make_model, evaluator.conditions = make_model, conditions
    data.loader, data.write_json = loader, write


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--dataset', choices=['ks50', 'vggsound'], required=True)
    p.add_argument('--phase', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--variant', choices=[*REFERENCES, *NAMES], required=True)
    p.add_argument('--severity', type=int, choices=[3, 4, 5], required=True)
    a = p.parse_args()
    install(a.run.resolve(), a.dataset, a.severity)
    evaluator.evaluate(a.run.resolve(), a.dataset, a.phase, a.seed, a.variant)
