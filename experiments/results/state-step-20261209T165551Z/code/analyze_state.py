"""Audit the registered state-LR run and bootstrap paired videos across seeds."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

import phase3_data as data
from analyze_plus import bootstrap
from dasp_plus import route_from_redundancy
from dasp_state import NAMES, policy_for
from evaluate_phase3 import summarize
from run_state import DEVELOPMENT, continuation_jobs, select


def read(path):
    return json.loads(path.read_text())


def label(job):
    dataset, phase, seed, variant, _ = job
    return f'{dataset}-{phase}-{seed}-{variant}'


def main(run, allow_operational_stop=False):
    assert not (run / 'artifact-manifest.json').exists(), 'Archive is already sealed'
    protocol, status = read(run / 'protocol.json'), read(run / 'status.json')
    complete = status['state'] == 'complete'
    if complete:
        assert (run / 'exit-code').read_text().strip() == '0'
    else:
        assert allow_operational_stop and status['state'] == 'failed'
        assert 'Operational stop: reserve 25 minutes' in status['error']
        assert (run / 'exit-code').read_text().strip() == '1'
    for path, digest in protocol['input_sha256'].items():
        assert data.digest(path) == digest, path
    for dataset in ('ks50', 'vggsound'):
        smoke = read(run / f'smoke-{dataset}.json')
        assert smoke['complete'] and smoke['legacy_logits_and_parameter_parity']
        assert smoke['method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_state.py')
        assert len(smoke['transitions']) == 5
    development = {name: read(run / f'vggsound-state_dev_s5-1-{name}.json') for name in DEVELOPMENT}
    decision = select(development)
    assert decision == read(run / 'selection.json')
    assert status['selected'] == decision['selected']
    planned = [('vggsound', 'state_dev_s5', 1, name, 5) for name in DEVELOPMENT]
    if decision['selected']:
        planned += continuation_jobs()
    expected = {label(job): job for job in planned}
    finished = {job['label']: job for job in status['jobs'] if job['state'] == 'complete'}
    assert len(finished) == len(status['jobs']), 'Unfinished or failed evaluations require separate recovery'
    assert set(finished) <= set(expected)
    if complete:
        assert set(finished) == set(expected)
    assert all(job['exit_code'] == 0 for job in finished.values())
    assert not list(run.glob('*.partial.json'))
    results, summaries, condition_rows = {}, [], []
    batches = steps = instances = calibrations = lr_batches = 0
    max_calibration_error = 0.
    for name in expected:
        if name not in finished:
            continue
        dataset, phase, seed, variant, severity = expected[name]
        value = read(run / (name + '.json'))
        assert value['complete'] and value['severity'] == severity
        assert (value['dataset'], value['phase'], value['seed'], value['variant']) == (dataset, phase, seed, variant)
        assert value['state_method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_state.py')
        assert value['state_evaluator_sha256'] == data.digest(data.ROOT / 'experiments/evaluate_state.py')
        assert value['method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_phase3.py')
        assert value['evaluator_sha256'] == data.digest(data.ROOT / 'experiments/evaluate_phase3.py')
        assert value['threshold_sha256'] == data.digest(run / f'thresholds-{dataset}.json')
        assert set(value['rows']) == set(data.CONDITIONS)
        assert summarize(value['rows']) == value['summary']
        assert value['numeric_policy'] == {'autocast': 'fp16', 'initial_scale': 4096 if dataset == 'vggsound' else 65536}
        split = 'dev' if phase == 'state_dev_s5' else 'holdout'
        assert value['split'] == split
        cfg = data.settings(dataset, seed)
        calibration = read(run / f'thresholds-{dataset}.json')
        policy = policy_for(variant, dataset, calibration) if variant in NAMES else None
        if policy is not None:
            assert value['policy'] == policy
        results[(dataset, phase, seed, variant)] = value
        summaries.append({'dataset': dataset, 'phase': phase, 'seed': seed, 'variant': variant,
                          'severity': severity, **value['summary']})
        for key, row in value['rows'].items():
            assert row['n'] == len(row['ids']) == len(row['labels']) == len(row['predictions'])
            assert len(set(row['ids'])) == row['n']
            assert set(row['ids']) == set(protocol['splits'][dataset][split])
            assert row['condition'] == data.CONDITIONS[key]
            assert row['correct'] == sum(p == y for p, y in zip(row['predictions'], row['labels']))
            assert row['n'] == sum(b['n'] for b in row['batches'])
            assert row['correct'] == sum(b['correct'] for b in row['batches'])
            instances += row['n']; batches += len(row['batches'])
            truth = 'both' if key.startswith('dual_') else 'audio' if key.startswith('audio_') else 'video' if key.startswith('video_') else 'clean'
            for b in row['batches']:
                assert b['optimizer_steps'] == b['expected_optimizer_steps']
                steps += b['optimizer_steps']
                if key == 'clean':
                    assert b['optimizer_steps'] == 0
                if b.get('gate') == 'both':
                    assert b['kl'] == 0
                if policy is not None:
                    thresholds = policy.get('full_batch_thresholds', calibration['thresholds']['64']) if b['n'] == 64 else calibration['thresholds']['64']
                    assert b['thresholds_used'] == thresholds and b['threshold_batch_size'] == b['n']
                    assert (b['quadrant'], b['gate']) == route_from_redundancy(
                        b['r_audio'], b['r_video'], thresholds, cfg.DASP.DELTA, policy['fallback'])
                    both = b['quadrant'] == 'both' and 'both_plastic_lrs' in policy
                    rates = policy['both_plastic_lrs'] if both else policy['plastic_lrs']
                    assert b['external_lrs'] == {side: float(cfg.OPTIM.LR)*r for side, r in rates.items()}
                    assert b['state_lr_branch'] == ('both' if both else 'default')
                    assert b['scoring_route_correct'] == (b['quadrant'] == truth)
                    lr_batches += 1
                    if b['optimizer_steps']:
                        sides = ('a', 'v') if b['gate'] == 'both' else (b['gate'],)
                        for side in sides:
                            assert b['gradient_norms']['external_adapter_' + side] > 0
                            if policy.get('ln_layers'):
                                assert b['gradient_norms']['ln_' + side] > 0
                        if b['gate'] == 'both':
                            assert not any(k.startswith('internal_adapter') for k in b['gradient_norms'])
                for c in b.get('calibration_by_side', {}).values():
                    assert c['target'] == .03
                    error = abs(c['actual_relative_step']/c['target'] - 1)
                    assert error <= .10
                    calibrations += 1
                    max_calibration_error = max(max_calibration_error, error)
            condition_rows.append({'dataset': dataset, 'phase': phase, 'seed': seed, 'variant': variant,
                'severity': severity, 'condition': key, 'n': row['n'], 'correct': row['correct'],
                'accuracy_pct': 100*row['correct']/row['n'], 'batches': len(row['batches']),
                'steps': sum(b['optimizer_steps'] for b in row['batches']),
                'correct_quadrants': sum(b.get('quadrant') == truth for b in row['batches']) if policy is not None else None,
                'quadrants': json.dumps(Counter(str(b.get('quadrant')) for b in row['batches'])),
                'routes': json.dumps(Counter(str(b.get('gate')) for b in row['batches'])),
                'seconds': row['seconds'], 'peak_MiB': row['peak_MiB']})
    # Verify common inputs and clean outputs within every dataset/phase/seed.
    groups = defaultdict(list)
    for (dataset, phase, seed, variant), value in results.items():
        groups[(dataset, phase, seed)].append(value)
    for values in groups.values():
        ref = values[0]
        for value in values[1:]:
            for key, row in value['rows'].items():
                assert row['ids'] == ref['rows'][key]['ids'] and row['labels'] == ref['rows'][key]['labels']
            assert value['rows']['clean']['predictions'] == ref['rows']['clean']['predictions']
    comparisons = {}
    condition_groups = {'dual': list(data.DUALS), 'single': list(data.SINGLES),
                        'audio': [k for k in data.SINGLES if k.startswith('audio_')],
                        'video': [k for k in data.SINGLES if k.startswith('video_')]}
    for dataset, phase in sorted({key[:2] for key in results}):
        for reference in ('baseline', 'dual_lr4', 'size_plus', 'state_no_ln', 'fixed_a4'):
            seeds = sorted(seed for d, p, seed, name in results if d == dataset and p == phase and name == 'state_plus'
                           and (dataset, phase, seed, reference) in results)
            if not seeds:
                continue
            candidate = {'rows': {f'{seed}/{key}': row for seed in seeds
                         for key, row in results[(dataset, phase, seed, 'state_plus')]['rows'].items()}}
            control = {'rows': {f'{seed}/{key}': row for seed in seeds
                       for key, row in results[(dataset, phase, seed, reference)]['rows'].items()}}
            estimates = {}
            for group, keys in condition_groups.items():
                estimate = bootstrap(candidate, control, [f'{seed}/{key}' for seed in seeds for key in keys])
                estimate.update(seeds=seeds, conditions_per_seed=len(keys),
                    interpretation='Paired bootstrap clusters every observed seed and condition of the same video; conditional on these adaptation streams, no multiple-comparison correction.')
                estimates[group] = estimate
            differences = {key: 100*float(np.mean([
                results[(dataset, phase, seed, 'state_plus')]['rows'][key]['correct']/results[(dataset, phase, seed, 'state_plus')]['rows'][key]['n'] -
                results[(dataset, phase, seed, reference)]['rows'][key]['correct']/results[(dataset, phase, seed, reference)]['rows'][key]['n']
                for seed in seeds])) for key in data.CONDITIONS}
            comparisons[f'{dataset}/{phase}/state_plus-vs-{reference}'] = {
                'seeds': seeds, 'groups': estimates, 'condition_difference_pp': differences}
    audit = {'evaluations': len(results), 'planned_evaluations': len(expected), 'conditions': len(condition_rows),
             'instances': instances, 'batches': batches, 'optimizer_steps': steps, 'calibrations': calibrations,
             'max_calibration_relative_error': max_calibration_error, 'lr_and_threshold_batches_verified': lr_batches,
             'input_hashes_verified': len(protocol['input_sha256']), 'clean_prediction_parity': True,
             'development_decision_recomputed': True, 'matrix_complete': complete,
             'missing_evaluations': sorted(set(expected)-set(finished))}
    analysis = {'complete': True, 'audit': audit, 'selection': decision, 'summaries': summaries,
                'comparisons': comparisons, 'prior_exposure': protocol['prior_exposure'],
                'analysis_sha256': data.digest(__file__)}
    data.write_json(run / 'analysis.json', analysis)
    with (run / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(condition_rows[0]))
        writer.writeheader();writer.writerows(condition_rows)
    lines = ['# 状态感知双损步长：实测', '', f"开发晋级：{decision['selected']}；计划矩阵完成：{complete}。", '',
             '| 数据集 | 阶段 | 种子 | 方法 | 双损 % | 单损 % | 音频 % | 视觉 % |',
             '|---|---|---:|---|---:|---:|---:|---:|']
    for r in summaries:
        lines.append('| ' + ' | '.join([r['dataset'], r['phase'], str(r['seed']), r['variant']] +
            [f'{100*r[key]:.3f}' for key in ('dual_mean', 'single_mean', 'audio_mean', 'video_mean')]) + ' |')
    lines += ['', '| 比较 | 种子 | 条件 | 差异 pp | 95%配对区间 pp |', '|---|---|---|---:|---|']
    for name, comparison in comparisons.items():
        for group in ('dual', 'single'):
            r = comparison['groups'][group];lo, hi = r['ci95_pp']
            lines.append(f"| {name} | {comparison['seeds']} | {group} | {r['difference_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '## 审计与范围', '', json.dumps(audit, ensure_ascii=False), '',
              '既有视频、既有severity3/4路由诊断；不是全新盲测。区间按同视频的所有种子和条件聚类5000次，条件于已观察适应流，未作多重比较校正。',
              'KS50未改变学习率配置，是原组合的回归。逐条件负收益见analysis.json和results.csv。未运行P6。']
    (run / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(audit), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--allow-operational-stop', action='store_true')
    args = parser.parse_args()
    main(args.run.resolve(), args.allow_operational_stop)
