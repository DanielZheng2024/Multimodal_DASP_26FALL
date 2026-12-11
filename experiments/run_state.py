"""Run one registered state-LR hypothesis; confirmations depend only on development."""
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
from run_plus import fingerprint_paths as previous_inputs

DEVELOPMENT = ['baseline', 'dual_lr4', 'size_plus', 'state_no_ln', 'fixed_a4', 'state_plus']
VGG_CONFIRM = ['baseline', 'dual_lr4', 'size_plus', 'state_no_ln', 'state_plus']


def read(path):
    return json.loads(path.read_text())


def continuation_jobs():
    jobs = []
    for seed in (1, 2, 3):
        jobs.extend(('vggsound', 'state_confirm_s5', seed, n, 5) for n in VGG_CONFIRM)
    for seed in (1, 2, 3):
        jobs.extend(('ks50', 'state_confirm_s5', seed, n, 5) for n in ('dual_lr4', 'state_plus'))
    for severity in (3, 4):
        for dataset, names in [('vggsound', ['dual_lr4', 'size_plus', 'state_plus']),
                               ('ks50', ['dual_lr4', 'state_plus'])]:
            jobs.extend((dataset, f'state_expand_s{severity}', 1, n, severity) for n in names)
    return jobs


def select(values):
    candidate, reference = values['state_plus'], values['size_plus']
    gains = {k: candidate['summary'][k + '_mean'] - reference['summary'][k + '_mean']
             for k in ('dual', 'audio', 'video')}
    gains['dual_vs_old'] = candidate['summary']['dual_mean'] - values['dual_lr4']['summary']['dual_mean']
    gains['single_vs_no_ln'] = candidate['summary']['single_mean'] - values['state_no_ln']['summary']['single_mean']
    parity = candidate['rows']['clean']['predictions'] == reference['rows']['clean']['predictions']
    selected = min(gains['dual'], gains['dual_vs_old']) >= .002 and min(
        gains['audio'], gains['video'], gains['single_vs_no_ln']) >= -.002 and parity
    return {'selected': selected, 'gains': gains, 'clean_parity': parity,
            'confirmation_used_for_selection': False}


def main(run):
    data.setup()
    protocol_file = run / 'protocol.json'
    if protocol_file.exists():
        protocol, status = read(protocol_file), read(run / 'status.json')
        assert status['state'] != 'complete'
    else:
        paths = previous_inputs() + [data.ROOT / 'experiments' / name for name in (
            'dasp_state.py', 'evaluate_state.py', 'smoke_state.py', 'run_state.py',
            'STATE_PLAN_20261210.md', 'evaluate_plus_size.py')]
        paths += [run / name for name in ('thresholds-ks50.json', 'thresholds-vggsound.json', 'input-roadmap.md')]
        protocol = {'created_utc': datetime.now(timezone.utc).isoformat(),
                    'input_sha256': {str(p): data.digest(p) for p in sorted(set(paths))},
                    'development': DEVELOPMENT, 'vgg_confirmation': VGG_CONFIRM,
                    'continuation': continuation_jobs(), 'maximum_evaluations': 37,
                    'conditions': data.CONDITIONS, 'seeds': [1, 2, 3], 'batch_size': 64,
                    'splits': {d: data.splits(d) for d in ('ks50', 'vggsound')},
                    'prior_exposure': 'Previously observed videos; severity3/4 had routing diagnostics, not blind.',
                    'deadline': read(run / 'deadline.json') if (run / 'deadline.json').exists() else None}
        data.write_json(protocol_file, protocol)
        code = run / 'code/tree'
        for path in paths:
            if path.is_relative_to(data.ROOT) and path.suffix in ('.py', '.yaml', '.md', '.csv') and not path.is_relative_to(run):
                target = code / path.relative_to(data.ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        status = {'state': 'preflight', 'started_utc': datetime.now(timezone.utc).isoformat(),
                  'smoke': [], 'jobs': []}

    def verify():
        for path, digest in protocol['input_sha256'].items():
            assert data.digest(path) == digest, path

    def save():
        data.write_json(run / 'status.json', status)

    def execute(dataset, phase, seed, name, severity):
        label = f'{dataset}-{phase}-{seed}-{name}'
        output = run / (label + '.json')
        if output.exists():
            result = read(output)
            assert result['complete'] and result['state_method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_state.py')
            return result
        if protocol['deadline']:
            remaining = (datetime.fromisoformat(protocol['deadline']['estimated_shutdown_utc']) - datetime.now(timezone.utc)).total_seconds()
            if remaining < 25*60:
                raise TimeoutError('Operational stop: reserve 25 minutes for verified archival before scheduled shutdown.')
        argv = [sys.executable, '-u', 'experiments/evaluate_state.py', str(run), '--dataset', dataset,
                '--phase', phase, '--seed', str(seed), '--variant', name, '--severity', str(severity)]
        job = {'label': label, 'dataset': dataset, 'phase': phase, 'seed': seed, 'variant': name,
               'severity': severity, 'state': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(), 'argv': argv}
        status['jobs'].append(job)
        status.update(state='running', stage=phase)
        save()
        start = time.perf_counter()
        with (run / (label + '.log')).open('x') as log:
            process = subprocess.run(argv, cwd=data.ROOT, env={**os.environ, 'OMP_NUM_THREADS': '4'},
                                     stdout=log, stderr=subprocess.STDOUT)
        job.update(state='complete' if process.returncode == 0 else 'failed', exit_code=process.returncode,
                   seconds=time.perf_counter()-start)
        save()
        assert process.returncode == 0, label
        result = read(output)
        assert result['complete']
        print('RESULT ' + json.dumps({'label': label, **result['summary']}), flush=True)
        return result

    try:
        verify();save()
        for dataset in ('ks50', 'vggsound'):
            if (run / f'smoke-{dataset}.json').exists():
                assert read(run / f'smoke-{dataset}.json')['complete']
                continue
            status.update(state='preflight', stage='smoke-' + dataset);save()
            with (run / f'smoke-{dataset}.log').open('x') as log:
                p = subprocess.run([sys.executable, '-u', 'experiments/smoke_state.py', str(run), '--dataset', dataset],
                                   cwd=data.ROOT, env={**os.environ, 'OMP_NUM_THREADS': '4'}, stdout=log, stderr=subprocess.STDOUT)
            assert p.returncode == 0, 'smoke-' + dataset
            status['smoke'].append(dataset);save()
        verify()
        development = {name: execute('vggsound', 'state_dev_s5', 1, name, 5) for name in DEVELOPMENT}
        decision = select(development)
        if (run / 'selection.json').exists():
            assert read(run / 'selection.json') == decision
        else:
            data.write_json(run / 'selection.json', decision)
        status['selected'] = decision['selected'];save()
        if decision['selected']:
            for job in continuation_jobs():
                execute(*job)
        verify()
        status.update(state='complete', finished_utc=datetime.now(timezone.utc).isoformat(), hashes_reverified=True)
        save();(run / 'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed', error=traceback.format_exc())
        save();(run / 'exit-code').write_text('1\n')
        raise


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
