"""Audit classification results for the separate size-matched calibration test."""
import json
from pathlib import Path
import shutil
import sys

import phase3_data as data
from analyze_plus import bootstrap
from evaluate_phase3 import summarize
from evaluate_plus_size import MATCHED


def read(path):
    return json.loads(path.read_text())


def main(parent):
    run = parent / 'vgg-size-threshold'
    protocol, status = read(run / 'protocol.json'), read(run / 'status.json')
    assert status['state'] == 'complete' and (run / 'exit-code').read_text().strip() == '0'
    for path, digest in protocol['input_sha256'].items(): assert data.digest(path) == digest
    assert data.digest(parent / 'protocol.json') == protocol['main_protocol_sha256']
    original_thresholds = read(run / 'thresholds-vggsound.json')['thresholds']['64']
    jobs = [('p5_dev', name) for name in MATCHED]
    if status['selected']: jobs.append(('p5_confirm', status['selected']))
    summaries, comparisons, routing = [], {}, []
    instances = batches = steps = calibrations = 0
    for phase, name in jobs:
        value = read(run / f'vggsound-{phase}-1-{name}.json')
        assert value['complete'] and value['size_wrapper_sha256'] == data.digest(data.ROOT / 'experiments/evaluate_plus_size.py')
        assert value['p5_method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_plus.py')
        reference = read(parent / f'vggsound-{phase}-1-{MATCHED[name]}.json')
        recalc = summarize(value['rows'])
        for key in ('dual_mean', 'single_mean', 'audio_mean', 'video_mean', 'clean'):
            assert recalc[key] == value['summary'][key]
        summaries.append({'phase': phase, 'variant': name, **value['summary']})
        for key, row in value['rows'].items():
            other = reference['rows'][key]
            assert row['ids'] == other['ids'] and row['labels'] == other['labels']
            assert row['n'] == len(row['predictions']) == len(row['ids'])
            assert row['correct'] == sum(p == y for p, y in zip(row['predictions'], row['labels']))
            if key == 'clean': assert row['predictions'] == other['predictions']
            instances += row['n']; batches += len(row['batches'])
            truth = 'both' if key.startswith('dual_') else 'audio' if key.startswith('audio_') else 'video' if key.startswith('video_') else 'clean'
            correct_routes = 0
            for b in row['batches']:
                expected = value['full_batch_thresholds'] if b['n'] == 64 else original_thresholds
                assert b['thresholds_used'] == expected and b['threshold_batch_size'] == b['n']
                assert b['optimizer_steps'] == b['expected_optimizer_steps']
                if key == 'clean': assert b['optimizer_steps'] == 0
                if b['gate'] == 'both': assert b['kl'] == 0
                steps += b['optimizer_steps']
                correct_routes += b['quadrant'] == truth
                for c in b.get('calibration_by_side', {}).values():
                    assert abs(c['actual_relative_step'] / c['target'] - 1) <= .10
                    calibrations += 1
            routing.append({'phase': phase, 'variant': name, 'condition': key, 'batches': len(row['batches']),
                            'correct_quadrants': correct_routes, 'accuracy_change_pp': 100*(row['correct']-other['correct'])/row['n']})
        comparisons[f'{phase}/{name}-vs-{MATCHED[name]}'] = {
            group: bootstrap(value, reference, keys) for group, keys in [('dual', list(data.DUALS)), ('single', list(data.SINGLES))]}
    audit = {'evaluations': len(jobs), 'conditions': 16*len(jobs), 'instances': instances, 'batches': batches,
             'optimizer_steps': steps, 'calibrations': calibrations, 'actual_batch_size_thresholds_verified': True,
             'matched_inputs_and_clean_parity': True}
    data.write_json(run / 'analysis.json', {'complete': True, 'audit': audit, 'summaries': summaries,
                    'comparisons': comparisons, 'routing': routing, 'selection': read(run / 'selection.json'),
                    'development_informed': True, 'analysis_sha256': data.digest(__file__)})
    lines = ['# VGG实际批大小阈值修复：实测', '',
             '补充由开发集尾批诊断启发，VGG确认开始前登记；原主矩阵结果不变。', '',
             '| 阶段 | 方法 | 双损 % | 单损 % |', '|---|---|---:|---:|']
    for row in summaries:
        lines.append(f"| {row['phase']} | {row['variant']} | {100*row['dual_mean']:.3f} | {100*row['single_mean']:.3f} |")
    lines += ['', '| 与匹配对照比较 | 条件 | 差异 pp | 95%配对区间 pp |', '|---|---|---:|---|']
    for name, groups in comparisons.items():
        for group, row in groups.items():
            lo, hi = row['ci95_pp']
            lines.append(f"| {name} | {group} | {row['difference_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '选择：' + str(status['selected']), '',
              '既有确认集、单种子；视频配对区间条件于已观察流，不重新适应，未作多重比较校正。', '', json.dumps(audit)]
    (run / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shutil.copy2(__file__, run / 'code' / Path(__file__).name)
    print(json.dumps(audit))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
