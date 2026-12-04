"""Audit a completed token-selection run without loading a model or changing results."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def close(a, b):
    assert a is None and b is None or a is not None and b is not None and abs(a-b) < 1e-10, (a, b)


def aggregate(rows, segment):
    values = {k: v['segments'][segment]['accuracy'] for k, v in rows.items()}
    def mean(keys):
        data = [values[k] for k in keys if values[k] is not None]
        return float(np.mean(data)) if data else None
    return dict(corrupt_mean=mean(k for k in values if k != 'clean'),
                video_mean=mean(k for k in values if k.startswith('video')),
                audio_mean=mean(k for k in values if k.startswith('audio')), clean=values['clean'])


def mean_summary(results, segment='all'):
    metrics = [r['summary'] if segment == 'all' else r['segments'][segment] for r in results]
    return {k: float(np.mean([x[k] for x in metrics])) if metrics[0][k] is not None else None for k in metrics[0]}


def paired(results_a, results_b, group='corrupt', segment='all', repeats=5000):
    """Cluster by video, preserving paired seeds/conditions; intervals condition on observed streams."""
    assert len(results_a) == len(results_b)
    changes = defaultdict(lambda: [0., 0.])
    better = worse = 0
    for a, b in zip(results_a, results_b):
        assert a['seed'] == b['seed']
        for name, row in a['rows'].items():
            if group == 'corrupt' and name == 'clean':
                continue
            if group in ['video', 'audio'] and not name.startswith(group):
                continue
            if group not in ['corrupt', 'video', 'audio'] and name != group:
                continue
            other = b['rows'][name]
            assert row['ids'] == other['ids'] and row['labels'] == other['labels']
            indices = range(row['n']) if segment == 'all' else range(min(512, row['n'])) if segment == 'first8' else range(512, row['n'])
            for i in indices:
                delta = int(row['predictions'][i] == row['labels'][i]) - int(other['predictions'][i] == other['labels'][i])
                item = changes[row['ids'][i]]
                item[0] += delta
                item[1] += 1
                better += delta > 0
                worse += delta < 0
    data = np.array([changes[k] for k in sorted(changes)], dtype=float)
    assert len(data)
    rng = np.random.default_rng(20261204)
    estimates = []
    for start in range(0, repeats, 100):
        sampled = data[rng.integers(0, len(data), size=(min(100, repeats-start), len(data)))].sum(1)
        estimates.extend(100*sampled[:, 0]/sampled[:, 1])
    return {'delta_pp': float(100*data[:, 0].sum()/data[:, 1].sum()),
            'video_bootstrap_95_pp': np.quantile(estimates, [.025, .975]).tolist() if estimates else None,
            'videos': len(data), 'paired_observations': int(data[:, 1].sum()),
            'recovered': int(better), 'lost': int(worse), 'bootstrap_repeats': repeats,
            'seeds': [r['seed'] for r in results_a]}


def main(directory, root):
    run = Path(directory).resolve()
    root = Path(root).resolve()
    status = read(run/'status.json')
    assert status['state'] == 'complete' and (run/'exit-code').read_text().strip() == '0'
    protocol = read(run/'protocol.json')
    selection = read(run/'selection.json')
    smoke = read(run/'smoke.json')
    assert smoke['complete'] and smoke['method_sha256'] == protocol['hashes']['experiments/ks50_tokens.py']
    assert not any(read(run/'control-parity.json').values())
    supporting = read(run/'supporting-source-hashes.json')['hashes']
    source_hashes = {**supporting, **protocol['hashes']}
    for path, expected in source_hashes.items():
        assert digest(root/path) == expected, path
        frozen = run/'code/frozen'/path
        if frozen.exists():
            assert digest(frozen) == expected, str(frozen)
    assert not list(run.rglob('*.partial.json'))
    assert set(protocol['splits']['dev']).isdisjoint(protocol['splits']['holdout'])
    results = {}
    overview = []
    audit_rows = []
    canonical_labels = {}
    total_observations = total_batches = 0
    for job in status['jobs']:
        assert job['state'] == 'complete' and job['exit_code'] == 0
        parent = run if job['suite'] == 'original' else run/'reserved'
        file = parent/f"{job['phase']}-{job['seed']}-{job['variant']}.json"
        result = read(file)
        identity = (job['suite'], job['phase'], job['seed'], job['variant'])
        assert identity not in results
        results[identity] = result
        assert result['complete'] and result['trainable_params'] == 1277952
        assert result['method_sha256'] == protocol['hashes']['experiments/ks50_tokens.py']
        assert result['policy'] == protocol['variants'][job['variant']]
        for key in ['suite', 'phase', 'seed', 'variant']:
            assert result[key] == job[key]
        assert set(result['rows']) == set(protocol['suites'][job['suite']])
        counts = Counter()
        for name, row in result['rows'].items():
            n = len(row['ids'])
            assert n == row['n'] == len(row['labels']) == len(row['predictions']) == len(set(row['ids']))
            assert set(row['ids']) == set(protocol['splits'][job['phase']])
            assert all(isinstance(v, int) and 0 <= v < 50 for v in row['predictions']+row['labels'])
            spec = protocol['suites'][job['suite']][name]
            assert row['domain'] == spec['domain'] and row['severity'] == spec['severity']
            for video, label in zip(row['ids'], row['labels']):
                assert canonical_labels.setdefault(video, label) == label
            correct = [int(p == y) for p, y in zip(row['predictions'], row['labels'])]
            assert sum(correct) == row['correct']
            for segment, values in [('all', correct), ('first8', correct[:512]), ('later', correct[512:])]:
                record = row['segments'][segment]
                assert record['n'] == len(values) and record['correct'] == sum(values)
                close(record['accuracy'], sum(values)/len(values) if values else None)
            assert sum(b['n'] for b in row['batches']) == n
            assert len(row['batches']) == (n+63)//64
            total_observations += n
            total_batches += len(row['batches'])
            for batch in row['batches']:
                counts['batches'] += 1
                counts['routed'] += bool(batch['routed'])
                counts['optimizer_steps'] += bool(batch['optimizer_stepped'])
                counts['amp_skips'] += bool(batch['updated'] and not batch['optimizer_stepped'])
                counts['extra_encoder_calls'] += batch.get('extra_encoder_calls', 0)
                if name == 'clean':
                    assert not batch['routed'] and not batch['optimizer_stepped'] and batch['gate'] is None
                if batch['routed']:
                    counts['wrong_route'] += batch['gate'] != ('v' if name.startswith('video') else 'a')
                if result['policy']['signal'] != 'none' and batch['routed']:
                    close(batch['damaged_weight_mean'], .75)
                    assert batch['extra_encoder_calls'] == int(result['policy']['signal'] == 'stability')
                    assert batch['token_allocation'] == result['policy']['allocation']
            audit_rows.append(dict(suite=job['suite'], phase=job['phase'], seed=job['seed'], variant=job['variant'],
                                   condition=name, n=n, correct=row['correct'], accuracy=100*row['segments']['all']['accuracy'],
                                   first8=100*row['segments']['first8']['accuracy'],
                                   later=None if row['segments']['later']['accuracy'] is None else 100*row['segments']['later']['accuracy'],
                                   seconds=row['seconds'], peak_MiB=row['peak_MiB']))
        for segment in ['all', 'first8', 'later']:
            expected = aggregate(result['rows'], segment)
            recorded = result['summary'] if segment == 'all' else result['segments'][segment]
            for key in expected:
                close(expected[key], recorded[key])
        overview.append(dict(suite=job['suite'], phase=job['phase'], seed=job['seed'], variant=job['variant'],
                             summary=result['summary'], segments=result['segments'], job_seconds=job['seconds'],
                             evaluation_seconds=sum(row['seconds'] for row in result['rows'].values()),
                             peak_MiB=max(row['peak_MiB'] for row in result['rows'].values()), **counts))
    for (suite, phase, seed, variant), result in results.items():
        baseline = results[(suite, phase, seed, 'baseline')]
        for name, row in result['rows'].items():
            reference = baseline['rows'][name]
            assert row['ids'] == reference['ids'] and row['labels'] == reference['labels']
            if name == 'clean' or variant == 'control':
                assert row['predictions'] == reference['predictions']
    expected_jobs = 46 if selection['selected'] else 21
    assert len(results) == expected_jobs, (len(results), expected_jobs)
    manifest_path = run/'reserved-data/data-manifest.json'
    data_status = read(run/'reserved-data/data-status.json')
    data_manifest = read(manifest_path)
    assert data_status['state'] == 'complete' and digest(manifest_path) == data_status['manifest_sha256']
    assert set(data_manifest['video_ids']) == set(protocol['splits']['holdout'])
    assert len(data_manifest['files']) == 3936
    for path, expected in data_manifest['input_hashes'].items():
        assert digest(root/path) == expected, path
    def check_data(item):
        assert digest(root/item['path']) == item['sha256'], item['path']
        assert (root/item['path']).stat().st_size == item['bytes']
        assert digest(root/item['source']) == item['source_sha256'], item['source']
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check_data, data_manifest['files']))
    reserved_used = any(suite == 'reserved' for suite, _, _, _ in results)
    assert reserved_used == bool(selection['selected'])
    comparisons = {}
    for suite in ['original', 'reserved']:
        for candidate in selection['best_by_signal'].values():
            seeds = sorted(seed for s, phase, seed, v in results if s == suite and phase == 'holdout' and v == candidate)
            if not seeds:
                continue
            for reference in ['baseline', 'plastic_lr4', candidate+'_random', candidate+'_uniform']:
                a = [results[(suite, 'holdout', seed, candidate)] for seed in seeds]
                b = [results[(suite, 'holdout', seed, reference)] for seed in seeds]
                key = f'{suite}:{candidate}-vs-{reference}'
                comparisons[key] = {segment: {group: paired(a, b, group, segment, repeats=5000 if segment == 'all' and group == 'corrupt' else 0) for group in ['corrupt', 'video', 'audio', 'clean']}
                                    for segment in ['all', 'first8', 'later']}
                comparisons[key]['conditions'] = {name: paired(a, b, name, repeats=0) for name in a[0]['rows']}
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), complete=True,
                  analysis_script_sha256=digest(Path(__file__)),
                  run_id=run.name, selected=selection['selected'], best_by_signal=selection['best_by_signal'],
                  jobs=len(results), condition_rows=len(audit_rows), predictions=total_observations, batches=total_batches,
                  source_files_verified=len(source_hashes), reserved_files_verified=len(data_manifest['files']),
                  reserved_accuracy_observed=reserved_used, frozen_hashes_verified=True,
                  no_op_prediction_parity=True, all_clean_prediction_parity=True,
                  trainable_params=1277952, main_wall_seconds=status['seconds'],
                  evaluation_seconds=sum(x['evaluation_seconds'] for x in overview),
                  peak_MiB=max(x['peak_MiB'] for x in overview),
                  overview=overview, comparisons=comparisons,
                  limitations=['Development and old holdout videos were reused from previous experiments.',
                               'New reserved conditions, if evaluated, reuse existing holdout videos.',
                               'Bootstrap resamples paired video IDs, conditional on observed online streams; it does not rerun adaptation.',
                               'One-seed long-stream results are exploratory diagnostics, never a replacement selection set.',
                               'Token weights use plastic LR x4; a standalone gain at original LR was not evaluated.',
                               'No parameter sweep beyond the two fixed signals and three application sites in the preregistration.',
                               'End-to-end timing includes data loading and is not an isolated kernel benchmark; original baseline has less diagnostic logging than the LR x4 reference.'])
    write(run/'analysis.json', report)
    with (run/'results.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(audit_rows[0]))
        writer.writeheader();writer.writerows(audit_rows)
    lines = [f'# Token Reliability experiment — {run.name}', '',
             'Kinetics50 single-modality corruptions. New execution; baseline code/defaults and historical results unchanged. No Git commit or push.', '',
             f"Audit: {len(results)} completed evaluation jobs; {len(audit_rows)} condition rows; {total_observations:,} predictions; all clean predictions match the original baseline. No-op control matches all 3,486 development predictions.", '',
             'Method: original modality gate; frozen cross-attention support or 2% RMS weak-input feature stability; top half damaged tokens weight 1, remainder 0.5, healthy tokens weight 1. Attention-key bias and/or normalized pooling. Scores and weights detached. Plastic LR x4; stable LR unchanged. Random and uniform controls match total weights and score-computation cost.', '',
             '## Development (498 videos per condition, seed 1)', '',
             '| Variant | Corrupt % | Video % | Audio % | Clean % | vs LR x4 pp |',
             '|---|---:|---:|---:|---:|---:|']
    reference = results[('original', 'dev', 1, 'plastic_lr4')]['summary']['corrupt_mean']
    for x in overview:
        if x['phase'] != 'dev':continue
        score = x['summary']
        lines.append(f"| {x['variant']} | {100*score['corrupt_mean']:.4f} | {100*score['video_mean']:.4f} | {100*score['audio_mean']:.4f} | {100*score['clean']:.4f} | {100*(score['corrupt_mean']-reference):+.4f} |")
    lines += ['', 'Promotion requires at least +0.2 pp over both original and LR x4, +0.1 pp over both matched controls, and clean loss no more than 0.5 pp.', '',
              'Frozen selection: ' + (', '.join(selection['selected']) if selection['selected'] else 'none; no candidate met every requirement.') + '', '',
              '## Original holdout: fixed seed-1 long-stream diagnostics', '',
              '1,968 videos per condition; first 8 batches = 512, later = 1,456. These results do not change the frozen development selection.', '',
              '| Variant | Corrupt % | Video % | Audio % | Clean % | First 8 % | Later % | Eval seconds | Peak MiB |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in overview:
        if (x['suite'], x['phase'], x['seed']) != ('original', 'holdout', 1):continue
        s = x['summary']
        lines.append(f"| {x['variant']} | {100*s['corrupt_mean']:.4f} | {100*s['video_mean']:.4f} | {100*s['audio_mean']:.4f} | {100*s['clean']:.4f} | {100*x['segments']['first8']['corrupt_mean']:.4f} | {100*x['segments']['later']['corrupt_mean']:.4f} | {x['evaluation_seconds']:.1f} | {x['peak_MiB']:.1f} |")
    for suite in ['original', 'reserved']:
        if not selection['selected']:break
        lines += ['', f'## {suite.title()} confirmation (seeds 1/2/3)', '',
                  '| Variant | Corrupt % | Video % | Audio % | Clean % | First 8 % | Later % |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for variant in selection['confirmation_variants']:
            items = [results[(suite, 'holdout', seed, variant)] for seed in [1, 2, 3]]
            s = mean_summary(items);early = mean_summary(items, 'first8');late = mean_summary(items, 'later')
            lines.append(f"| {variant} | {100*s['corrupt_mean']:.4f} | {100*s['video_mean']:.4f} | {100*s['audio_mean']:.4f} | {100*s['clean']:.4f} | {100*early['corrupt_mean']:.4f} | {100*late['corrupt_mean']:.4f} |")
    lines += ['', '## Paired comparisons', '',
              'Video-cluster bootstrap (5,000 resamples). Conditional on the observed online stream(s); one-seed diagnostics are not independent confirmation. No multiplicity correction.', '',
              '| Suite / comparison | Seeds | Delta pp | 95% interval pp | First 8 delta pp | Later delta pp |',
              '|---|---|---:|---|---:|---:|']
    for key, value in comparisons.items():
        full = value['all']['corrupt'];low, high = full['video_bootstrap_95_pp']
        lines.append(f"| {key} | {full['seeds']} | {full['delta_pp']:+.4f} | [{low:+.4f}, {high:+.4f}] | {value['first8']['corrupt']['delta_pp']:+.4f} | {value['later']['corrupt']['delta_pp']:+.4f} |")
    lines += ['', '## Cost and evidence', '',
              f"Main scheduled evaluations: {status['seconds']/60:.2f} min wall time on one RTX4090; data generation and smoke tests excluded. Peak PyTorch allocated memory: {report['peak_MiB']/1024:.2f} GiB. Timing includes each process/model setup; compare evaluation-only times in the table for method overhead.", '',
              f"Reserved data: 3,936 generated files, each output and source hash reverified. Accuracy observed: {reserved_used}. If false, no reserved inference was run; conditions remain unused for model selection/evaluation.", '',
              'Evidence: [protocol](protocol.json), [frozen selection](selection.json), [smoke tests](smoke.json), [audit and paired statistics](analysis.json), [per-condition CSV](results.csv), original per-job JSON/log files and [data manifest](reserved-data/data-manifest.json).', '',
              '## Limitations', ''] + ['- '+x for x in report['limitations']] + ['']
    (run/'README.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ['overview', 'comparisons', 'limitations']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('--root', default='/workspace/DASP')
    args = parser.parse_args()
    main(args.directory, args.root)
