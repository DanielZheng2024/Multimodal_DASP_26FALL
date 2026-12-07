"""Post-hoc exact-configuration repeats for the continual observer discrepancy."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(directory):
    parent = Path(directory).resolve()
    root = parent.parents[1]
    run = parent / 'numeric-repeat'
    run.mkdir(exist_ok=False)
    names = ['plastic_lr4', 'shift_observer_lr4']
    protocol = {'created_utc': datetime.now(timezone.utc).isoformat(),
                'purpose': 'Repeat each exact configuration after observing 2/10458 prediction changes (net -1 correct) in the reverse observer control. No parameter or selection changes.',
                'dataset': 'ks50', 'phase': 'continual_reverse', 'seed': 1, 'variants': names,
                'parent_protocol_sha256': digest(parent / 'protocol.json'),
                'method_sha256': digest(root / 'experiments/dasp_phase3.py'),
                'evaluator_sha256': digest(root / 'experiments/evaluate_phase3.py'),
                'script_sha256': digest(Path(__file__))}
    write(run / 'protocol.json', protocol)
    shutil.copy2(parent / 'thresholds-ks50.json', run / 'thresholds-ks50.json')
    (run / 'code').mkdir()
    shutil.copy2(__file__, run / 'code' / Path(__file__).name)
    status = {'state': 'waiting_for_main_and_pair_audit', 'jobs': []}
    write(run / 'status.json', status)
    try:
        while True:
            states = [read(base / 'status.json')['state'] for base in (parent, parent / 'pair-audit')]
            if states == ['complete', 'complete']:
                break
            if 'failed' in states:
                raise RuntimeError('Parent run needs recovery')
            time.sleep(5)
        started = time.perf_counter()
        status.update(state='running', started_utc=datetime.now(timezone.utc).isoformat())
        for name in names:
            label = 'ks50-continual_reverse-1-' + name
            argv = [sys.executable, '-u', 'experiments/evaluate_phase3.py', str(run),
                    '--dataset', 'ks50', '--phase', 'continual_reverse', '--seed', '1', '--variant', name]
            job = {'label': label, 'state': 'running', 'argv': argv}
            status['jobs'].append(job)
            write(run / 'status.json', status)
            before = time.perf_counter()
            with (run / (label + '.log')).open('x') as log:
                process = subprocess.run(argv, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                         env={**os.environ, 'OMP_NUM_THREADS': '4'})
            job.update(state='complete' if process.returncode == 0 else 'failed',
                       exit_code=process.returncode, seconds=time.perf_counter() - before)
            write(run / 'status.json', status)
            assert process.returncode == 0, label
        values = {}
        for origin, base in [('original', parent), ('repeat', run)]:
            for name in names:
                value = read(base / f'ks50-continual_reverse-1-{name}.json')
                assert value['complete'] and value['method_sha256'] == protocol['method_sha256']
                assert value['evaluator_sha256'] == protocol['evaluator_sha256']
                for row in value['rows'].values():
                    assert row['correct'] == sum(p == y for p, y in zip(row['predictions'], row['labels']))
                    assert all(b['optimizer_steps'] == b.get('expected_optimizer_steps', 0) for b in row['batches'])
                values[origin + '/' + name] = value
        comparisons = {}
        pairs = [('original/' + n, 'repeat/' + n) for n in names]
        pairs += [(origin + '/plastic_lr4', origin + '/shift_observer_lr4') for origin in ('original', 'repeat')]
        for left, right in pairs:
            n = changes = net = 0
            rows = {}
            for key, row in values[left]['rows'].items():
                other = values[right]['rows'][key]
                assert row['ids'] == other['ids'] and row['labels'] == other['labels']
                count = sum(p != q for p, q in zip(row['predictions'], other['predictions']))
                delta = other['correct'] - row['correct']
                n += row['n']; changes += count; net += delta
                if count:
                    rows[key] = {'prediction_changes': count, 'net_correct_right_minus_left': delta}
            comparisons[left + ' -> ' + right] = {'scored_instances': n, 'prediction_changes': changes,
                'net_correct_right_minus_left': net, 'gain_pp': net / n * 100, 'changed_conditions': rows}
        assert digest(root / 'experiments/dasp_phase3.py') == protocol['method_sha256']
        assert digest(root / 'experiments/evaluate_phase3.py') == protocol['evaluator_sha256']
        summary = {'complete': True, 'formal_jobs': 2, 'conditions': 42, 'scored_instances': 20916,
                   'comparisons': comparisons, 'selection_unchanged': True,
                   'results': {k: v['summary'] for k, v in values.items()}}
        write(run / 'summary.json', summary)
        status.update(state='complete', seconds=time.perf_counter() - started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write(run / 'status.json', status)
        (run / 'exit-code').write_text('0\n')
        print(json.dumps(summary), flush=True)
    except Exception:
        status.update(state='failed', error=traceback.format_exc())
        write(run / 'status.json', status)
        (run / 'exit-code').write_text('1\n')
        raise


if __name__ == '__main__':
    main(sys.argv[1])
