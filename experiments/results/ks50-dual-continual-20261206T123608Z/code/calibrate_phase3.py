"""Freeze a clean-only threshold rule, then audit unseen severity/order settings."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import phase3_data as data
from models.model import get_model
from methods.dasp import calculate_redundancy_with_filter


def collect(model, dataset, condition, severity, seed, batch):
    loader, ids = data.loader(dataset, condition, severity, seed=seed, batch=batch)
    rows = []
    for audio, video, labels in loader:
        with torch.no_grad(), torch.amp.autocast('cuda'):
            _, za, zv, ha, hv = model.module(audio.cuda(), video.cuda(), 'tta')
            ra, rv = calculate_redundancy_with_filter(ha, hv)
        rows.append({'n': len(labels), 'audio': ra, 'video': rv})
    return {'ids': ids, 'batches': rows}


def main(directory, dataset, validate):
    data.setup();run = Path(directory);run.mkdir(parents=True, exist_ok=True)
    output = run / ('thresholds-' + dataset + '.json')
    assert not output.exists()
    rule = {'rule': 'max(clean maximum + 0.05, clean mean + 6 * population std)',
            'calibration': 'clean dev, order seed 1, batch sizes 64 and 32',
            'validation': 'severity 3/4, seed 2 batch64 and seed3 batch32; no threshold retuning',
            'script_sha256': data.digest(__file__), 'data_sha256': data.digest(data.__file__),
            'historical_exposure': 'Severity5 redundancy distributions and clean+0.005 failure were observed in the previous round; the rule is frozen before severity3/4 validation.'}
    data.write_json(run / ('threshold-rule-' + dataset + '.json'), rule)
    data.seed_all(1)
    model = get_model(data.settings(dataset), 50 if dataset == 'ks50' else 309, 'cuda').eval().requires_grad_(False)
    calibration, thresholds = {}, {}
    start = time.perf_counter()
    for batch in (64, 32):
        row = collect(model, dataset, {}, 0, 1, batch);calibration[str(batch)] = row
        thresholds[str(batch)] = {}
        for side in ('audio', 'video'):
            values = np.array([v[side] for v in row['batches']])
            thresholds[str(batch)][side] = max(float(values.max()) + .05, float(values.mean() + 6 * values.std()))
    data.write_json(output, {'complete': True, 'rule': rule, 'thresholds': thresholds,
                            'calibration': calibration, 'seconds': time.perf_counter() - start})
    print('THRESHOLDS ' + json.dumps(thresholds), flush=True)
    if validate:
        validations = {}
        for severity in (3, 4):
            for batch, seed in ((64, 2), (32, 3)):
                for key, condition in data.CONDITIONS.items():
                    label = f's{severity}-b{batch}-seed{seed}-{key}'
                    row = collect(model, dataset, condition, severity, seed, batch)
                    truth = 'both' if len(condition) == 2 else next(iter(condition), 'clean')
                    for item in row['batches']:
                        item['predicted'] = data.quadrant(item['audio'], item['video'], thresholds[str(batch)])
                    row.update(truth=truth, correct=sum(b['predicted'] == truth for b in row['batches']),
                               severity=severity, batch_size=batch, seed=seed)
                    validations[label] = row
                    data.write_json(run / ('routing-validation-' + dataset + '.partial.json'), validations)
                    print('ROUTE ' + json.dumps({'label': label, 'correct': row['correct'], 'batches': len(row['batches'])}), flush=True)
        data.write_json(run / ('routing-validation-' + dataset + '.json'), {
            'complete': True, 'threshold_sha256': data.digest(output), 'rows': validations,
            'seconds': time.perf_counter() - start})
        (run / ('routing-validation-' + dataset + '.partial.json')).unlink()


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--dataset', default='ks50');p.add_argument('--validate', action='store_true')
    args = p.parse_args();main(args.directory, args.dataset, args.validate)
