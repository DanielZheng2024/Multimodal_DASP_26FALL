"""Post-run paired diagnostics; no effect on frozen choices or online methods."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(directory):
    run = Path(directory).resolve()
    inputs = {}

    def read(path):
        inputs[path.relative_to(run).as_posix()] = digest(path)
        return json.loads(path.read_text())

    def result(dataset, phase, variant):
        value = read(run / f'{dataset}-{phase}-1-{variant}.json')
        assert value['complete']
        return value

    assert read(run / 'status.json')['state'] == 'complete'
    assert read(run / 'pair-audit/status.json')['state'] == 'complete'
    pair_summary = read(run / 'pair-audit/summary.json')
    assert pair_summary['complete']
    pair_candidate = read(run / 'pair-audit/ks50-dual_confirm-1-dual_lr4.json')
    pair_reference = read(run / 'pair-audit/ks50-dual_confirm-1-plastic_lr4.json')
    pair_conditions = {}
    for key, row in pair_candidate['rows'].items():
        other = pair_reference['rows'][key]
        assert row['ids'] == other['ids'] and row['labels'] == other['labels']
        pair_conditions[key] = {
            'gain_pp_vs_lr4': (row['correct'] - other['correct']) / row['n'] * 100,
            'prediction_changes_vs_lr4': sum(p != q for p, q in zip(row['predictions'], other['predictions'])),
            'correctness_changes_vs_lr4': sum((p == y) != (q == y) for p, q, y in
                zip(row['predictions'], other['predictions'], row['labels']))}
    numeric = read(run / 'numeric-repeat/summary.json') if (run / 'numeric-repeat').exists() else None
    if numeric is not None:
        assert numeric['complete']
    matched = read(run / 'modality-control/summary.json') if (run / 'modality-control').exists() else None
    if matched is not None:
        assert matched['complete']
    vgg_ln = read(run / 'vgg-ln-transfer/summary.json') if (run / 'vgg-ln-transfer').exists() else None
    if vgg_ln is not None:
        assert vgg_ln['complete']
    numerical = read(run / 'vgg-numerics-protocol.json') if (run / 'vgg-numerics-protocol.json').exists() else None

    def comparison(dataset, phases, candidate, reference, group):
        differences = []
        expected_ids = None
        for phase in phases:
            left, right = result(dataset, phase, candidate), result(dataset, phase, reference)
            for key, row in left['rows'].items():
                if key == 'clean' or (group != 'all' and not key.startswith(group + '_')):
                    continue
                other = right['rows'][key]
                assert row['ids'] == other['ids'] and row['labels'] == other['labels']
                per_id = {i: int(p == y) - int(q == y) for i, p, q, y in
                          zip(row['ids'], row['predictions'], other['predictions'], row['labels'])}
                ids = sorted(per_id)
                if expected_ids is None:
                    expected_ids = ids
                assert ids == expected_ids
                differences.append([per_id[i] for i in ids])
        values = np.mean(differences, axis=0)
        rng = np.random.default_rng(20261206)
        draws = np.concatenate([values[rng.integers(0, len(values), (250, len(values)))].mean(1)
                                for _ in range(20)])
        return {'gain_pp': float(values.mean() * 100),
                'ci95_pp': (np.quantile(draws, [.025, .975]) * 100).tolist(),
                'videos': len(values), 'condition_order_pairs': len(differences),
                'phases': phases, 'seed': 1}

    continual = {}
    for dataset, orders in [('ks50', ['continual_forward', 'continual_reverse']),
                            ('vggsound', ['continual_forward'])]:
        for phases in [*[ [phase] for phase in orders ], *([orders] if len(orders) > 1 else [])]:
            key = dataset + '/' + '+'.join(phases)
            references = ('plastic_lr4', 'periodic_reset_lr4') + (('shift_observer_lr4',) if dataset == 'ks50' else ())
            continual[key] = {reference: {group: comparison(dataset, phases, 'shift_reset_lr4', reference, group)
                              for group in ('all', 'audio', 'video')}
                              for reference in references}

    observer_checks = {}
    for phase in ('continual_forward', 'continual_reverse'):
        left, right = result('ks50', phase, 'plastic_lr4'), result('ks50', phase, 'shift_observer_lr4')
        fields = ('r_audio', 'r_video', 'gate', 'expected_optimizer_steps', 'optimizer_steps')
        changes = dict.fromkeys(fields, 0)
        first_loss_change = None
        for key, row in left['rows'].items():
            other = right['rows'][key]
            assert row['ids'] == other['ids'] and row['labels'] == other['labels']
            for a, b in zip(row['batches'], other['batches']):
                for field in fields:
                    changes[field] += a[field] != b[field]
                if first_loss_change is None and a['loss'] != b['loss']:
                    first_loss_change = {'condition': key, 'stream_batch': a['stream_batch'],
                                         'lr4_loss': a['loss'], 'observer_loss': b['loss']}
        observer_checks[phase] = {'batch_field_changes': changes, 'first_loss_change': first_loss_change}

    keep = result('ks50', 'dual_dev', 'quadrant_kl_lr1')
    drop = result('ks50', 'dual_dev', 'quadrant_nokl_lr1')
    ablation = {}
    for key, row in keep['rows'].items():
        if not key.startswith('dual_'):
            continue
        other = drop['rows'][key]
        assert row['ids'] == other['ids'] and row['labels'] == other['labels']
        ablation[key] = {'prediction_changes': sum(p != q for p, q in zip(row['predictions'], other['predictions'])),
                         'net_correct_without_kl': other['correct'] - row['correct'],
                         'mean_kl_when_enabled': float(np.mean([b['kl'] for b in row['batches']])),
                         'mean_kl_when_disabled': float(np.mean([b['kl'] for b in other['batches']]))}

    routing = {}
    for dataset, phase in [('ks50', 'dual_dev'), ('vggsound', 'vgg_transfer'), ('vggsound', 'vgg_confirm')]:
        value = result(dataset, phase, 'dual_lr4')
        baseline = result(dataset, phase, 'baseline')
        lr4 = result(dataset, phase, 'plastic_lr4')
        confusion = Counter()
        by_condition = {}
        for key, row in value['rows'].items():
            reference = lr4['rows'][key]
            assert row['ids'] == reference['ids'] and row['labels'] == reference['labels']
            truth = 'both' if len(row['condition']) == 2 else next(iter(row['condition']), 'clean')
            correct = 0
            for batch in row['batches']:
                predicted = batch['quadrant']
                confusion[truth + '->' + predicted] += 1
                correct += truth == predicted
            by_condition[key] = {'correct_batches': correct, 'batches': len(row['batches']),
                                 'updates': sum(b['optimizer_steps'] for b in row['batches']),
                                 'baseline_skipped_batches': sum(b['optimizer_steps']==0 for b in baseline['rows'][key]['batches']),
                                 'prediction_changes_vs_lr4': sum(p != q for p, q in zip(row['predictions'], reference['predictions'])),
                                 'gain_pp_vs_lr4': (row['correct'] - reference['correct']) / row['n'] * 100}
        routing[dataset + '/' + phase] = {'confusion': dict(confusion), 'conditions': by_condition}

    output = {'complete': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'purpose': 'Post-run interpretation only; frozen selections unchanged.',
              'uncertainty': '5000 paired video-ID cluster bootstrap draws, conditional on the observed adaptation trajectories and orders; adaptation is not rerun in bootstrap.',
              'continual': continual, 'kl_ablation': ablation, 'routing': routing,
              'observer_checks': observer_checks,
              'additional_pair_audit': pair_summary,
              'heldout_pair_conditions': pair_conditions,
              'numeric_repeat': numeric['comparisons'] if numeric is not None else None,
              'matched_modality_control': matched,
              'additional_vgg_ln_transfer': vgg_ln,
              'vgg_numeric_policy': numerical,
              'input_sha256': inputs, 'analysis_script_sha256': digest(Path(__file__))}
    (run / 'additional-analysis.json').write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'complete': True, 'comparisons': len(continual), 'inputs': len(inputs)}))


if __name__ == '__main__':
    main(sys.argv[1])
