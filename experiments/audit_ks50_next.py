"""Final provenance, calibration, causal replay and historical-parity audit."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def main(directory):
    run = Path(directory).resolve()
    root = run.parents[1]
    status = read(run / 'status.json')
    summary = read(run / 'summary.json')
    protocol = read(run / 'protocol.json')
    recovery = read(run / 'recovery-protocol.json') if (run / 'recovery-protocol.json').exists() else None
    assert status['state'] == 'complete' and summary['complete']
    assert (run / 'exit-code').read_text().strip() == '0'
    assert not list(run.glob('*.partial.json'))
    hashes = {name: digest(root / name) == sha for name, sha in protocol['hashes'].items()}
    if recovery:
        hashes.update({'experiments/' + name: digest(root / 'experiments' / name) == sha
                       for name, sha in recovery['hashes'].items()})
    assert all(hashes.values()), hashes
    assert all(job['state'] == 'complete' for job in status['jobs'])

    historical = {}
    previous = run.parent / 'ks50-roadmap-20261206T092642Z'
    for name in ('baseline', 'plastic_lr4'):
        current = read(run / f'dev-1-{name}.json')
        old = read(previous / f'dev-1-{name}.json')
        for key, row in current['rows'].items():
            other = old['rows'][key]
            assert row['ids'] == other['ids'] and row['labels'] == other['labels']
            mismatches = sum(p != q for p, q in zip(row['predictions'], other['predictions']))
            historical[name + '/' + key] = {'n': row['n'], 'mismatches': mismatches}
            assert mismatches == 0
    write(run / 'historical-parity.json', historical)
    assert not any(read(run / 'control-parity.json').values())
    assert not any(read(run / 'reranking-capture-parity.json').values())

    phases = Counter()
    calibration = []
    conditions = samples = batches = 0
    peaks = []
    results = {}
    for label in summary['results']:
        value = read(run / (label + '.json'))
        results[label] = value
        phases[value['phase']] += 1
        peaks.append(value['summary']['peak_MiB'])
        for key, row in value['rows'].items():
            conditions += 1
            samples += row['n']
            batches += len(row['batches'])
            for batch in row['batches']:
                if 'expected_optimizer_steps' in batch:
                    assert batch['optimizer_steps'] == batch['expected_optimizer_steps']
                    assert batch['encoder_calls'] == 1
                if 'calibration' in batch:
                    item = batch['calibration']
                    assert abs(item['actual_relative_step'] / item['target'] - 1) <= .10
                    calibration.append({'job': label, 'condition': key, **item})
    assert len(results) == summary['audited_jobs']
    replay = {}
    for phase in ('dev', 'stress_forward', 'stress_reverse'):
        a = results[phase + '-1-replay_history']
        b = results[phase + '-1-repeat_current']
        assert a['summary']['optimizer_steps'] == b['summary']['optimizer_steps']
        replay[phase] = a['summary']['optimizer_steps']
        for key, row in a['rows'].items():
            for left, right in zip(row['batches'], b['rows'][key]['batches']):
                for field in ('n', 'stream_batch', 'optimizer_steps', 'encoder_calls', 'history_batches', 'arrival'):
                    assert left[field] == right[field]
                assert left['history_batches'] <= 2
                if left['arrival'] == 0:
                    assert left['extra_steps'] == 0
    smoke = read(run / 'smoke.json')
    assert smoke['complete'] and set(smoke['records']) == set(protocol['variants'])
    assert all(smoke['mathematics'].values())
    result = {
        'complete': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'formal_jobs': len(results), 'jobs_by_phase': dict(phases),
        'conditions': conditions, 'scored_instances': samples, 'batches': batches,
        'historical_predictions': sum(row['n'] for row in historical.values()),
        'historical_mismatches': 0, 'control_mismatches': 0, 'reranking_mismatches': 0,
        'skipped_planned_updates': 0, 'replay_equal_steps_by_phase': replay,
        'input_hashes': hashes, 'smoke_variants': len(smoke['records']),
        'calibration_count': len(calibration),
        'maximum_relative_calibration_error': max(abs(c['actual_relative_step'] / c['target'] - 1) for c in calibration),
        'calibrations': calibration, 'peak_allocated_MiB': max(peaks),
        'selected': summary['selection']['variants'],
        'controller_seconds': status['seconds'], 'recovered_controller_audit_failures': int(recovery is not None),
        'recovery_record': 'recovery-protocol.json' if recovery else None,
        'audit_script_sha256': digest(Path(__file__))}
    write(run / 'final-audit.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_hashes', 'calibrations')}))


if __name__ == '__main__':
    main(sys.argv[1])
