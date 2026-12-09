"""Audit the separately registered VGG audio-LR supplement."""
import json
from pathlib import Path
import shutil
import sys

import phase3_data as data
from analyze_plus import bootstrap
from evaluate_phase3 import summarize


def read(path):
    return json.loads(path.read_text())


def main(parent):
    run = parent / 'vgg-a4v1'
    status = read(run / 'status.json')
    protocol = read(run / 'protocol.json')
    assert status['state'] == 'complete' and (run / 'exit-code').read_text().strip() == '0'
    for path, digest in protocol['input_sha256'].items():
        assert data.digest(path) == digest
    assert data.digest(parent / 'protocol.json') == protocol['main_protocol_sha256']
    phases = ['p5_dev', 'p5_confirm'] if status['selected'] else ['p5_dev']
    rows, comparisons = [], {}
    instances = batches = steps = calibrations = 0
    for phase in phases:
        values = {n: read(run / f'vggsound-{phase}-1-{n}.json') for n in ('fallback_a4v1', 'plus_a4v1')}
        source = read(parent / f'vggsound-{phase}-1-source.json')
        for name, value in values.items():
            assert value['complete'] and value['policy']['plastic_lrs'] == {'a': 4, 'v': 1}
            assert value['p5_method_sha256'] == data.digest(data.ROOT / 'experiments/dasp_plus.py')
            assert value['vgg_lr_wrapper_sha256'] == data.digest(data.ROOT / 'experiments/evaluate_plus_vgg_lr.py')
            recalculated = summarize(value['rows'])
            for key in ('dual_mean', 'single_mean', 'audio_mean', 'video_mean', 'clean'):
                assert recalculated[key] == value['summary'][key]
            assert value['rows']['clean']['predictions'] == source['rows']['clean']['predictions']
            for key, result in value['rows'].items():
                other = source['rows'][key]
                assert result['ids'] == other['ids'] and result['labels'] == other['labels']
                assert result['n'] == len(result['predictions']) == len(result['ids'])
                assert result['correct'] == sum(p == y for p, y in zip(result['predictions'], result['labels']))
                instances += result['n']
                batches += len(result['batches'])
                for b in result['batches']:
                    assert b['optimizer_steps'] == b['expected_optimizer_steps']
                    steps += b['optimizer_steps']
                    if key == 'clean': assert b['optimizer_steps'] == 0
                    if b['gate'] == 'both': assert b['kl'] == 0
                    for c in b.get('calibration_by_side', {}).values():
                        assert abs(c['actual_relative_step'] / c['target'] - 1) <= .10
                        calibrations += 1
            rows.append({'phase': phase, 'variant': name, **value['summary']})
        for name in ('fallback_a4v1', 'dual_lr4', 'plus'):
            reference = values[name] if name in values else read(parent / f'vggsound-{phase}-1-{name}.json')
            comparisons[f'{phase}/plus_a4v1-vs-{name}'] = {
                group: bootstrap(values['plus_a4v1'], reference, keys)
                for group, keys in [('dual', list(data.DUALS)), ('single', list(data.SINGLES))]}
    audit = {'evaluations': len(rows), 'conditions': 16*len(rows), 'instances': instances,
             'batches': batches, 'optimizer_steps': steps, 'calibrations': calibrations,
             'matched_inputs_and_clean_parity': True}
    data.write_json(run / 'analysis.json', {'complete': True, 'audit': audit, 'summaries': rows,
                    'comparisons': comparisons, 'selection': read(run / 'selection.json'),
                    'development_informed': True, 'analysis_sha256': data.digest(__file__)})
    lines = ['# VGGSound 音频LR4/视觉LR1补充', '',
             '该补充由主矩阵开发结果启发，在VGG确认开始前单独登记。主矩阵结果保留。', '',
             '| 阶段 | 方法 | 双损 % | 单损 % | 音频单损 % | 视觉单损 % |',
             '|---|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| ' + ' | '.join([row['phase'], row['variant']] + [f'{100*row[k]:.3f}' for k in
                     ('dual_mean', 'single_mean', 'audio_mean', 'video_mean')]) + ' |')
    lines += ['', '| 比较 | 条件 | 差异 pp | 95%配对区间 pp |', '|---|---|---:|---|']
    for name, groups in comparisons.items():
        for group, row in groups.items():
            lo, hi = row['ci95_pp']
            lines.append(f"| {name} | {group} | {row['difference_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '区间条件于既有视频、单种子适应轨迹；不重新适应，未作多重比较校正。', '',
              '开发门槛通过：' + str(status['selected']), '', json.dumps(audit)]
    (run / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shutil.copy2(__file__, run / 'code' / Path(__file__).name)
    print(json.dumps(audit))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
