"""Combine P5 audits and independently recompute the registered development gates."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

import phase3_data as data
from analyze_plus import bootstrap


def read(path):
    return json.loads(path.read_text())


def gains_and_parity(candidate, reference):
    gains = {k: candidate['summary'][k + '_mean'] - reference['summary'][k + '_mean']
             for k in ('dual', 'audio', 'video')}
    parity = candidate['rows']['clean']['predictions'] == reference['rows']['clean']['predictions']
    return gains, parity


def main(parent):
    protocol = read(parent / 'protocol.json')
    status = read(parent / 'status.json')
    entropy = read(parent / 'entropy-selection.json')
    expected = []
    disjoint = {}
    for dataset in ('ks50', 'vggsound'):
        def primary(phase, name):
            return read(parent / f'{dataset}-{phase}-1-{name}.json')
        gains, parity = gains_and_parity(primary('p5_dev', 'plus_entropy'), primary('p5_dev', 'plus'))
        selected = gains['dual'] >= .002 and min(gains['audio'], gains['video']) >= -.002 and parity
        assert entropy[dataset] == {'gains': gains, 'clean_parity': parity, 'include_plus_entropy': selected}
        for phase, names in [('p5_dev', protocol['development']),
                             ('p5_confirm', protocol['confirmation'] + (['plus_entropy'] if selected else []))]:
            expected.extend(f'{dataset}-{phase}-1-{name}' for name in names)
        dev = set(primary('p5_dev', 'source')['rows']['clean']['ids'])
        confirm = set(primary('p5_confirm', 'source')['rows']['clean']['ids'])
        assert not dev.intersection(confirm)
        disjoint[dataset] = {'development': len(dev), 'confirmation': len(confirm), 'overlap': 0}
    expected_by_directory = {parent: expected}
    vgg_started = datetime.fromisoformat(next(j['started_utc'] for j in status['jobs']
                                             if j['label'] == 'vggsound-p5_confirm-1-source'))
    registration = {}
    for name in ('vgg-a4v1', 'vgg-size-threshold'):
        extra = read(parent / name / 'protocol.json')
        registered = datetime.fromisoformat(extra['registered_utc'])
        assert registered < vgg_started
        assert extra['main_protocol_sha256'] == data.digest(parent / 'protocol.json')
        registration[name] = {'registered_utc': registered.isoformat(),
                              'vgg_confirmation_started_utc': vgg_started.isoformat(),
                              'preceded_vgg_confirmation': True, 'development_informed': True}

    lr = parent / 'vgg-a4v1'
    candidate = read(lr / 'vggsound-p5_dev-1-plus_a4v1.json')
    control = read(lr / 'vggsound-p5_dev-1-fallback_a4v1.json')
    reference = read(parent / 'vggsound-p5_dev-1-dual_lr4.json')
    gains, parity = gains_and_parity(candidate, reference)
    gains['single_vs_matched'] = candidate['summary']['single_mean'] - control['summary']['single_mean']
    selected = gains['dual'] >= .002 and min(gains['audio'], gains['video'], gains['single_vs_matched']) >= -.002 and parity
    assert read(lr / 'selection.json') == {'selected': selected, 'gains': gains, 'clean_parity': parity}
    assert read(lr / 'status.json')['selected'] == selected
    expected_by_directory[lr] = [f'vggsound-{phase}-1-{name}'
                                for phase in (['p5_dev', 'p5_confirm'] if selected else ['p5_dev'])
                                for name in ('fallback_a4v1', 'plus_a4v1')]

    size = parent / 'vgg-size-threshold'
    matched = read(size / 'protocol.json')['matched_controls']
    decisions, eligible, scores = {}, [], {}
    for name, reference_name in matched.items():
        candidate = read(size / f'vggsound-p5_dev-1-{name}.json')
        reference = read(parent / f'vggsound-p5_dev-1-{reference_name}.json')
        gains, parity = gains_and_parity(candidate, reference)
        okay = gains['dual'] >= .002 and min(gains['audio'], gains['video']) >= -.002 and parity
        decisions[name] = {'eligible': okay, 'gains': gains, 'clean_parity': parity}
        scores[name] = candidate['summary']['dual_mean']
        if okay:
            eligible.append(name)
    selected = max(eligible, key=scores.get) if eligible else None
    assert read(size / 'selection.json') == {'selected': selected, 'decisions': decisions}
    assert read(size / 'status.json')['selected'] == selected
    expected_by_directory[size] = [f'vggsound-p5_dev-1-{name}' for name in matched]
    if selected:
        expected_by_directory[size].append(f'vggsound-p5_confirm-1-{selected}')

    # Secondary context contrasts, explicitly separate from the registered matched test.
    # They never affect selection or trigger additional evaluations.
    secondary = {}
    if selected:
        candidate = read(size / f'vggsound-p5_confirm-1-{selected}.json')
        for reference_name in ('baseline', 'dual_lr4'):
            reference = read(parent / f'vggsound-p5_confirm-1-{reference_name}.json')
            secondary[f'{selected}-vs-{reference_name}'] = {
                group: bootstrap(candidate, reference, keys)
                for group, keys in [('dual', list(data.DUALS)), ('single', list(data.SINGLES))]}

    totals = {key: 0 for key in ('evaluations', 'conditions', 'instances', 'batches', 'optimizer_steps', 'calibrations')}
    audits, max_calibration_error, seconds, peak = {}, 0., 0., 0.
    for directory, labels in expected_by_directory.items():
        state = read(directory / 'status.json')
        assert state['state'] == 'complete' and (directory / 'exit-code').read_text().strip() == '0'
        assert len(labels) == len(set(labels)) == len(state['jobs'])
        assert {j['label'] for j in state['jobs']} == set(labels)
        assert all(j['state'] == 'complete' and j['exit_code'] == 0 for j in state['jobs'])
        assert {p.stem for p in directory.glob('*-p5_*-1-*.json')} == set(labels)
        analysis = read(directory / 'analysis.json')
        assert analysis['complete'] and analysis['audit']['evaluations'] == len(labels)
        audits[directory.name] = analysis['audit']
        for key in totals:
            totals[key] += analysis['audit'][key]
        for label in labels:
            value = read(directory / (label + '.json'))
            seconds += value['summary']['seconds']
            peak = max(peak, value['summary']['peak_MiB'])
            for row in value['rows'].values():
                assert sum(b['n'] for b in row['batches']) == row['n']
                assert sum(b['correct'] for b in row['batches']) == row['correct']
                for b in row['batches']:
                    calibrations = b.get('calibration_by_side', {})
                    if not calibrations and 'calibration' in b:
                        calibrations = {'legacy': b['calibration']}
                    for c in calibrations.values():
                        max_calibration_error = max(max_calibration_error, abs(c['actual_relative_step'] / c['target'] - 1))
    assert max_calibration_error <= .10
    result = {'complete': True, 'totals': totals, 'component_audits': audits,
              'all_development_decisions_recomputed': True, 'exact_job_coverage': True,
              'split_disjointness': disjoint, 'supplement_registration': registration,
              'main_entropy_selection': entropy, 'lr_selection': read(lr / 'selection.json'),
              'size_selection': read(size / 'selection.json'),
              'secondary_size_comparisons': secondary,
              'secondary_comparison_scope': 'Descriptive context only; additional to the registered matched comparison; no selection or further evaluations.',
              'max_calibration_relative_error': max_calibration_error,
              'summed_evaluation_seconds': seconds, 'peak_MiB': peak,
              'audit_script_sha256': data.digest(__file__),
              'limitations': 'Single seed; previously observed confirmation videos; paired intervals condition on observed adaptation streams.'}
    data.write_json(parent / 'final-audit.json', result)
    shutil.copy2(__file__, parent / 'code' / Path(__file__).name)
    print(json.dumps(result))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
