"""Post-hoc batch-size diagnostic, using saved clean statistics; no GPU or rescoring."""
import hashlib
import json
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(path.read_text())


def threshold(rows, side):
    values = [r[side] for r in rows]
    return max(max(values) + .05, statistics.mean(values) + 6 * statistics.pstdev(values))


def state(ra, rv, thresholds):
    a, v = ra >= thresholds['audio'], rv >= thresholds['video']
    return 'both' if a and v else 'audio' if a else 'video' if v else 'clean'


def main(run):
    result = {'exploratory': True, 'scored_accuracy_rerun': False,
              'rule': 'Same clean-only max(maximum+0.05, mean+6*std), fitted on full-size batches; partial batches keep original thresholds.',
              'limitation': 'Post-hoc development routing diagnostic. It does not measure adaptation accuracy or validate a new method.',
              'datasets': {}}
    for dataset in ('ks50', 'vggsound'):
        calibration = read(run / ('thresholds-' + dataset + '.json'))
        statistics_by_size = {}
        for size in ('64', '32'):
            all_rows = calibration['calibration'][size]['batches']
            full = [r for r in all_rows if r['n'] == int(size)]
            statistics_by_size[size] = {
                'batches': len(all_rows), 'full_batches': len(full),
                'partial_batches': [r for r in all_rows if r['n'] != int(size)],
                'original': calibration['thresholds'][size],
                'full_only': {side: threshold(full, side) for side in ('audio', 'video')},
                'max_clean_batch_sizes': {side: max(all_rows, key=lambda row: row[side])['n'] for side in ('audio', 'video')}}
        path = run / f'{dataset}-p5_dev-1-baseline.json'
        observations = read(path)
        rows = []
        for key, row in observations['rows'].items():
            truth = 'both' if key.startswith('dual_') else 'audio' if key.startswith('audio_') else 'video' if key.startswith('video_') else 'clean'
            original, alternate = [], []
            for b in row['batches']:
                old = calibration['thresholds']['64']
                new = statistics_by_size['64']['full_only'] if b['n'] == 64 else old
                original.append(state(b['r_audio'], b['r_video'], old))
                alternate.append(state(b['r_audio'], b['r_video'], new))
            rows.append({'condition': key, 'truth': truth, 'batches': len(original),
                         'original_quadrant_correct': sum(s == truth for s in original),
                         'size_matched_quadrant_correct': sum(s == truth for s in alternate),
                         'original_states': {s: original.count(s) for s in set(original)},
                         'size_matched_states': {s: alternate.count(s) for s in set(alternate)}})
        result['datasets'][dataset] = {'calibration': statistics_by_size, 'development_routing': rows,
                                      'observation_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (run / 'threshold-batch-size-diagnostic.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# 阈值标定中的尾批影响（离线诊断）', '',
             '只复用已保存干净冗余统计与开发批次日志；没有重跑适应或产生新准确率。', '',
             '| 数据集 | B | 原音频阈值 | 原视觉阈值 | 同大小满批音频阈值 | 同大小满批视觉阈值 |',
             '|---|---:|---:|---:|---:|---:|']
    for dataset, value in result['datasets'].items():
        for size, cal in value['calibration'].items():
            lines.append(f"| {dataset} | {size} | {cal['original']['audio']:.6f} | {cal['original']['video']:.6f} | {cal['full_only']['audio']:.6f} | {cal['full_only']['video']:.6f} |")
    lines += ['', '| 数据集 | 条件 | 总批数 | 原绝对路由正确 | 按实际批大小拟合后正确 |', '|---|---|---:|---:|---:|']
    for dataset, value in result['datasets'].items():
        for row in value['development_routing']:
            if row['condition'] == 'clean' or 'glass_blur' in row['condition']:
                lines.append(f"| {dataset} | {row['condition']} | {row['batches']} | {row['original_quadrant_correct']} | {row['size_matched_quadrant_correct']} |")
    lines += ['', '这是事后开发诊断；新规则只用干净统计拟合，但是否提高适应准确率、是否泛化到确认数据尚未验证。',
              '本轮冻结阈值、正式结果和VGG学习率补充均保持不变。下一轮可单独验证实际batch大小一致的阈值或固定容量统计队列。']
    (run / 'THRESHOLD_DIAGNOSTIC.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
