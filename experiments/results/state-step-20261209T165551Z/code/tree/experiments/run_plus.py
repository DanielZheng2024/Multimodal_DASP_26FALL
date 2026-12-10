"""Frozen P5 matrix; fresh scoring, per-job logs, resumable completed jobs."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import phase3_data as data
from dasp_plus import NAMES, policy_for
from evaluate_plus import REFERENCES

CONFIRM = REFERENCES + ['fallback_lr4', 'fallback_modality_lr', 'plus']


def read(path):
    return json.loads(path.read_text())


def fingerprint_paths():
    paths = []
    for directory in ('models', 'methods', 'utils', 'datasets', 'preprocess'):
        paths.extend(p for p in (data.ROOT / directory).rglob('*.py') if '__pycache__' not in p.parts)
    dependencies = ['dasp_plus.py', 'evaluate_plus.py', 'run_plus.py', 'smoke_plus.py',
                    'P5_PLAN_20261209.md', 'phase3_data.py', 'evaluate_phase3.py',
                    'dasp_phase3.py', 'dasp_next.py', 'dasp_roadmap.py', 'ks50_adaptation.py', 'ks50_single.py']
    paths.extend(data.ROOT / 'experiments' / n for n in dependencies)
    paths.append(data.ROOT / 'conf.py')
    for dataset, checkpoint in [('ks50', 'ks50'), ('vggsound', 'vgg')]:
        paths.extend(data.ROOT / 'cfgs' / (dataset + '_c') / (n + '.yaml') for n in ('dasp', 'pta'))
        paths.extend((data.ROOT / 'datasets' / (dataset + '_list')).glob('*'))
        paths.append(data.ROOT / 'ckpt' / ('cav-mae-ft-' + checkpoint + '.pth'))
    paths.extend((data.ROOT / 'preprocess/noisy_audios').glob('*.wav'))
    paths.extend(Path('/workspace/DASP/prep') / n for n in ('fast_glass.py', 'glass_kernel.c', 'glass_kernel.so'))
    return sorted(set(p for p in paths if p.is_file()))


def main(run):
    data.setup()
    for dataset in ('ks50', 'vggsound'):
        smoke = read(run / ('smoke-' + dataset + '.json'))
        assert smoke['complete'] and smoke['method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_plus.py')
    proto_path = run / 'protocol.json'
    if proto_path.exists():
        protocol = read(proto_path)
        for path, digest in protocol['input_sha256'].items():
            assert data.digest(path) == digest, path
        status = read(run / 'status.json')
        assert status['state'] != 'complete'
    else:
        paths = fingerprint_paths() + [run / ('thresholds-' + d + '.json') for d in ('ks50', 'vggsound')]
        protocol = {'created_utc': datetime.now(timezone.utc).isoformat(),
                    'input_sha256': {str(p): data.digest(p) for p in paths},
                    'variants': {d: {n: policy_for(n, d) for n in NAMES} for d in ('ks50', 'vggsound')},
                    'references': REFERENCES, 'development': REFERENCES + NAMES, 'confirmation': CONFIRM,
                    'conditions': data.CONDITIONS, 'splits': {d: data.splits(d) for d in ('ks50', 'vggsound')},
                    'seed': 1, 'batch_size': 64, 'selection': 'P5_PLAN_20261209.md',
                    'label_usage': 'Only split stratification and scoring. Online inputs are audio/video tensors.',
                    'prior_exposure': 'These confirmation videos were observed in previous research rounds; regression/extension, not a new independent test.',
                    'all_scores_recomputed': True}
        data.write_json(proto_path, protocol)
        for path in paths:
            if path.suffix in ('.py', '.md', '.yaml', '.csv') and path.is_relative_to(data.ROOT):
                target = run / 'code/tree' / path.relative_to(data.ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        status = {'state': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(), 'jobs': []}
    start = time.perf_counter()

    def save():
        data.write_json(run / 'status.json', status)

    def evaluate(dataset, phase, name):
        label = f'{dataset}-{phase}-1-{name}'
        path = run / (label + '.json')
        if path.exists():
            result = read(path)
            assert result['complete'] and result['p5_method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_plus.py')
            return result
        argv = [sys.executable, '-u', 'experiments/evaluate_plus.py', str(run), '--dataset', dataset,
                '--phase', phase, '--seed', '1', '--variant', name]
        job = {'label': label, 'state': 'running', 'argv': argv, 'started_utc': datetime.now(timezone.utc).isoformat()}
        status.update(state='running', stage=dataset + '-' + phase)
        status['jobs'].append(job)
        save()
        before = time.perf_counter()
        with (run / (label + '.log')).open('x') as log:
            p = subprocess.run(argv, cwd=data.ROOT, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, 'OMP_NUM_THREADS': '4'})
        job.update(state='complete' if p.returncode == 0 else 'failed', exit_code=p.returncode,
                   seconds=time.perf_counter() - before)
        save()
        if p.returncode:
            raise RuntimeError('Job failed: ' + label)
        result = read(path)
        assert result['complete']
        print('RESULT ' + json.dumps({'label': label, **result['summary']}), flush=True)
        return result

    try:
        development = {}
        for dataset in ('ks50', 'vggsound'):
            development[dataset] = {name: evaluate(dataset, 'p5_dev', name) for name in REFERENCES + NAMES}
        decisions = {}
        for dataset, rows in development.items():
            base, soft = rows['plus'], rows['plus_entropy']
            gains = {k: soft['summary'][k + '_mean'] - base['summary'][k + '_mean'] for k in ('dual', 'audio', 'video')}
            parity = soft['rows']['clean']['predictions'] == base['rows']['clean']['predictions']
            decisions[dataset] = {'gains': gains, 'clean_parity': parity,
                                  'include_plus_entropy': gains['dual'] >= .002 and min(gains['audio'], gains['video']) >= -.002 and parity}
        decision_path = run / 'entropy-selection.json'
        if decision_path.exists():
            assert read(decision_path) == decisions
        else:
            data.write_json(decision_path, decisions)
        for dataset in ('ks50', 'vggsound'):
            names = CONFIRM + (['plus_entropy'] if decisions[dataset]['include_plus_entropy'] else [])
            for name in names:
                evaluate(dataset, 'p5_confirm', name)
        for path, digest in protocol['input_sha256'].items():
            assert data.digest(path) == digest, path
        status.update(state='complete', finished_utc=datetime.now(timezone.utc).isoformat(),
                      session_seconds=time.perf_counter() - start, hashes_reverified=True)
        save()
        (run / 'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed', error=traceback.format_exc(), session_seconds=time.perf_counter() - start)
        save()
        (run / 'exit-code').write_text('1\n')
        raise


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
