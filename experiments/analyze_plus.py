"""Paired P5 reporting and integrity checks; no model selection on confirmation."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
import phase3_data as data
from evaluate_phase3 import summarize


def bootstrap(candidate, reference, keys):
    by_video = {}
    for key in keys:
        a, b = candidate['rows'][key], reference['rows'][key]
        assert a['ids'] == b['ids'] and a['labels'] == b['labels']
        for video_id, p, q, y in zip(a['ids'], a['predictions'], b['predictions'], a['labels']):
            by_video.setdefault(video_id, []).append(int(p == y) - int(q == y))
    values = np.array([np.mean(v) for v in by_video.values()])
    assert all(len(v) == len(keys) for v in by_video.values())
    rng = np.random.default_rng(20261209)
    means = []
    for start in range(0, 5000, 100):
        indices = rng.integers(0, len(values), size=(min(100, 5000-start), len(values)))
        means.extend(values[indices].mean(1))
    return {'difference_pp': float(values.mean() * 100),
            'ci95_pp': (np.quantile(means, [.025, .975]) * 100).tolist(),
            'videos': len(values), 'conditions': len(keys), 'resamples': 5000,
            'interpretation': 'Video-cluster paired bootstrap conditional on the observed single-seed adaptation streams.'}


def main(run):
    protocol = json.loads((run / 'protocol.json').read_text())
    status = json.loads((run / 'status.json').read_text())
    assert status['state'] == 'complete' and (run / 'exit-code').read_text().strip() == '0'
    for path, digest in protocol['input_sha256'].items():
        assert data.digest(path) == digest, path
    selections = json.loads((run / 'entropy-selection.json').read_text())
    expected = []
    for dataset in ('ks50', 'vggsound'):
        for phase, names in [('p5_dev', protocol['development']), ('p5_confirm', protocol['confirmation'] +
                            (['plus_entropy'] if selections[dataset]['include_plus_entropy'] else []))]:
            expected.extend((dataset, phase, name) for name in names)
    results = {}
    condition_rows, summaries = [], []
    batches = steps = instances = calibrations = 0
    max_calibration_error = 0.
    method_sha = data.digest(data.ROOT / 'experiments/dasp_plus.py')
    for dataset, phase, name in expected:
        path = run / f'{dataset}-{phase}-1-{name}.json'
        value = json.loads(path.read_text())
        assert value['complete'] and value['p5_method_sha256'] == method_sha
        assert set(value['rows']) == set(data.CONDITIONS)
        recomputed = summarize(value['rows'])
        for key in ('dual_mean', 'single_mean', 'audio_mean', 'video_mean', 'clean', 'optimizer_steps'):
            assert abs(recomputed[key] - value['summary'][key]) < 1e-10, (path, key)
        results[(dataset, phase, name)] = value
        summaries.append({'dataset': dataset, 'phase': phase, 'variant': name, **value['summary']})
        for key, row in value['rows'].items():
            assert len(row['predictions']) == len(row['labels']) == len(row['ids']) == row['n']
            assert len(set(row['ids'])) == row['n']
            assert sum(p == y for p, y in zip(row['predictions'], row['labels'])) == row['correct']
            assert sum(b['n'] for b in row['batches']) == row['n']
            assert sum(b['correct'] for b in row['batches']) == row['correct']
            instances += row['n']
            batches += len(row['batches'])
            truth = 'both' if key.startswith('dual_') else 'a' if key.startswith('audio_') else 'v' if key.startswith('video_') else None
            routing_applicable = all('gate' in b for b in row['batches'])
            routes = Counter(str(b['gate']) for b in row['batches'] if 'gate' in b)
            quadrants = Counter(str(b['quadrant']) for b in row['batches'] if 'quadrant' in b)
            for b in row['batches']:
                assert b['optimizer_steps'] == b.get('expected_optimizer_steps', 0)
                steps += b['optimizer_steps']
                if b.get('gate') == 'both':
                    assert b['kl'] == 0
                cs = b.get('calibration_by_side', {})
                if not cs and 'calibration' in b:
                    cs = {str(b.get('gate')): b['calibration']}
                for c in cs.values():
                    error = abs(c['actual_relative_step'] / c['target'] - 1)
                    assert error <= .10
                    max_calibration_error = max(error, max_calibration_error)
                    calibrations += 1
            condition_rows.append({'dataset': dataset, 'phase': phase, 'variant': name, 'condition': key,
                                   'n': row['n'], 'correct': row['correct'], 'accuracy_pct': 100 * row['correct'] / row['n'],
                                   'batches': len(row['batches']), 'steps': sum(b['optimizer_steps'] for b in row['batches']),
                                   'actual_route_correct_batches': sum(b['gate'] == truth for b in row['batches']) if routing_applicable else None,
                                   'routes': json.dumps(routes), 'quadrants': json.dumps(quadrants),
                                   'seconds': row['seconds'], 'peak_MiB': row['peak_MiB']})
    for (dataset, phase, name), value in results.items():
        reference = results[(dataset, phase, 'source')]
        for key, row in value['rows'].items():
            assert row['ids'] == reference['rows'][key]['ids'] and row['labels'] == reference['rows'][key]['labels']
        if name != 'pta':
            assert value['rows']['clean']['predictions'] == reference['rows']['clean']['predictions']
            assert not any(b['optimizer_steps'] for b in value['rows']['clean']['batches'])
    comparisons = {}
    for dataset in ('ks50', 'vggsound'):
        for phase in ('p5_dev', 'p5_confirm'):
            pairs = [('plus', n) for n in ('baseline', 'plastic_lr4', 'dual_lr4', 'fallback_modality_lr', 'ln4_p3_modality_lr')]
            pairs += [('fallback_lr4', 'dual_lr4')]
            if phase == 'p5_dev':
                pairs += [('fallback_soft_entropy_lr4', 'fallback_soft_legacy_lr4'), ('plus_entropy', 'plus')]
            elif selections[dataset]['include_plus_entropy']:
                pairs += [('plus_entropy', 'plus')]
            for candidate, reference in pairs:
                a, b = results[(dataset, phase, candidate)], results[(dataset, phase, reference)]
                groups = {'dual': list(data.DUALS), 'single': list(data.SINGLES),
                          'audio': [k for k in data.SINGLES if k.startswith('audio_')],
                          'video': [k for k in data.SINGLES if k.startswith('video_')]}
                comparisons[f'{dataset}/{phase}/{candidate}-vs-{reference}'] = {
                    group: bootstrap(a, b, keys) for group, keys in groups.items()}
    analysis = {'complete': True, 'summaries': summaries, 'comparisons': comparisons,
                'audit': {'evaluations': len(expected), 'conditions': len(condition_rows), 'instances': instances,
                          'batches': batches, 'optimizer_steps': steps, 'calibrations': calibrations,
                          'max_calibration_relative_error': max_calibration_error,
                          'peak_MiB': max(r['peak_MiB'] for r in summaries), 'input_hashes_verified': len(protocol['input_sha256']),
                          'all_clean_predictions_equal_source_except_pta': True,
                          'analysis_script_sha256': data.digest(__file__)}}
    data.write_json(run / 'analysis.json', analysis)
    for filename, rows in [('results.csv', condition_rows), ('summary.csv', summaries)]:
        with (run / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ['# P5 DASP++ 实测结果', '',
             '全部方法先预测、后更新，每条件重置，B64，seed1。九双损、六单损及干净。',
             '开发/确认视频分割互斥，但确认视频已参与历史研究；本轮不是全新独立测试。', '',
             '| 数据集 | 阶段 | 方法 | 双损 % | 单损 % | 音频单损 % | 视觉单损 % | 干净 % |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append('| ' + ' | '.join([r['dataset'], r['phase'], r['variant']] +
                                      [f'{100*r[k]:.3f}' for k in ('dual_mean', 'single_mean', 'audio_mean', 'video_mean', 'clean')]) + ' |')
    lines += ['', '## 固定主方案确认差异', '', '| 数据集 | 对照 | 条件 | 差异 pp | 95% 配对区间 pp |',
              '|---|---|---|---:|---|']
    for key, groups in comparisons.items():
        if '/p5_confirm/plus-vs-' in key:
            for group in ('dual', 'single'):
                r = groups[group]
                lines.append(f"| {key.split('/')[0]} | {key.split('-vs-')[1]} | {group} | {r['difference_pp']:+.3f} | [{r['ci95_pp'][0]:+.3f}, {r['ci95_pp'][1]:+.3f}] |")
    lines += ['', '## 审计与限制', '',
              json.dumps(analysis['audit'], ensure_ascii=False), '',
              '区间按视频聚类重采样5000次，条件于单种子在线轨迹，不重新适应；未作多重比较校正。',
              '只做 P5；未运行 P6 mixed_domains、小batch或新一轮连续域软重置。',
              '完整逐样本与逐批记录见各评测JSON，逐条件结果见results.csv，配对区间见analysis.json。']
    (run / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(analysis['audit']), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
