"""Offline verification of published evidence, measured counts and run matrices."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/results/ks50-dual-continual-20261206T123608Z'


def digest(path, normalize=False):
    content = Path(path).read_bytes()
    return hashlib.sha256(content.replace(b'\r\n', b'\n') if normalize else content).hexdigest()


def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def verify():
    publication = load(ROOT / 'docs/publication-20261207.json')
    checked_files = checked_bytes = result_files = instances = batches = updates = 0
    for run, record in publication['runs'].items():
        directory = ROOT / 'experiments/results' / run
        assert digest(directory / 'artifact-manifest.json') == record['original_manifest_sha256']
        for name, expected in record['included'].items():
            path = directory / name
            assert path.stat().st_size == expected['bytes'], path
            assert digest(path) == expected['sha256'], path
            checked_files += 1
            checked_bytes += path.stat().st_size
            if path.suffix != '.json': continue
            value = load(path)
            if (not isinstance(value, dict) or not value.get('complete') or
                    not isinstance(value.get('rows'), dict) or 'variant' not in value or 'phase' not in value): continue
            result_files += 1
            for key, row in value['rows'].items():
                assert row['n'] == len(row['ids']) == len(row['labels']) == len(row['predictions']), (path, key)
                assert len(set(row['ids'])) == row['n'], (path, key)
                assert row['correct'] == sum(p == y for p, y in zip(row['predictions'], row['labels'])), (path, key)
                assert sum(b['n'] for b in row['batches']) == row['n'], (path, key)
                assert sum(b['correct'] for b in row['batches']) == row['correct'], (path, key)
                instances += row['n']
                for batch in row['batches']:
                    assert batch['optimizer_steps'] == batch.get('expected_optimizer_steps', 0), (path, key)
                    batches += 1
                    updates += batch['optimizer_steps']
            for group, prefixes in [('dual', ('dual_',)), ('single', ('audio_', 'video_')),
                                    ('audio', ('audio_',)), ('video', ('video_',))]:
                selected = [r['correct'] / r['n'] for k, r in value['rows'].items() if k.startswith(prefixes)]
                actual = value['summary'][group + '_mean']
                assert (actual is None and not selected) or (selected and abs(actual - statistics.mean(selected)) < 1e-12), (path, group)
    for relative, record in publication['source_files'].items():
        assert digest(ROOT / relative, True) == record['sha256_lf'], relative
    frozen = load(ROOT / 'docs/validated-runtime.json')['files']
    for relative, record in frozen.items():
        path = ROOT / relative
        assert digest(path, record['normalize_lf']) == record['sha256'], relative
        reference = ROOT / record['reference']
        if reference.is_file():
            assert digest(reference, record['normalize_lf']) == record['sha256'], relative
        if path.suffix == '.py': ast.parse(path.read_text(encoding='utf-8'), filename=relative)
    for relative in ['experiments/run_validated.py', 'experiments/verify_publication.py']:
        ast.parse((ROOT / relative).read_text(encoding='utf-8'), filename=relative)

    def accuracy(path, prefixes):
        value = load(path)
        return 100 * statistics.mean(r['correct'] / r['n'] for key, r in value['rows'].items() if key.startswith(prefixes))
    comparison = {}
    for dataset, directory, phase in [('ks50', RUN / 'pair-audit', 'dual_confirm'), ('vggsound', RUN, 'vgg_confirm')]:
        scores = {name: accuracy(directory / f'{dataset}-{phase}-1-{name}.json', ('dual_',))
                  for name in ['source', 'baseline', 'plastic_lr4', 'pta', 'dual_lr4']}
        scores['gain_over_lr4_pp'] = scores['dual_lr4'] - scores['plastic_lr4']
        comparison[dataset + '_dual'] = scores
    comparison['ks50_ln'] = {}
    for name in ['baseline', 'plastic_lr4', 'plastic_modality_lr', 'ln4_p3_modality_lr']:
        directory = RUN / 'modality-control' if name == 'plastic_modality_lr' else RUN
        seeds = [accuracy(directory / f'ks50-closure_confirm-{seed}-{name}.json', ('audio_', 'video_')) for seed in [1, 2, 3]]
        comparison['ks50_ln'][name] = {'seeds': seeds, 'mean': statistics.mean(seeds)}
    expected = [(comparison['ks50_dual']['dual_lr4'], 36.13651761517615),
                (comparison['vggsound_dual']['dual_lr4'], 16.217188061848256),
                (comparison['ks50_ln']['ln4_p3_modality_lr']['mean'], 68.26445347786811)]
    for actual, target in expected: assert abs(actual - target) < 1e-6, (actual, target)

    matrices = []
    for dataset in ['ks50', 'vggsound']:
        for recipe in ['dual', 'ln']:
            command = [sys.executable, str(ROOT / 'experiments/run_validated.py'), '--dataset', dataset,
                       '--recipe', recipe, '--dry-run']
            plan = json.loads(subprocess.check_output(command, text=True, cwd=ROOT))
            seeds = [1, 2, 3] if (dataset, recipe) == ('ks50', 'ln') else [1]
            expected_variants = {'source', 'baseline', 'plastic_lr4', 'pta', 'dual_lr4'} if recipe == 'dual' else {
                'source', 'baseline', 'plastic_lr4', 'plastic_modality_lr', 'ln4_p3_modality_lr'}
            assert {(j['seed'], j['variant']) for j in plan['jobs']} == {(s, v) for s in seeds for v in expected_variants}
            assert plan['phase'] == ('closure_confirm' if recipe == 'ln' else 'dual_confirm' if dataset == 'ks50' else 'vgg_confirm')
            assert plan['vgg_amp_initial_scale'] == (4096 if dataset == 'vggsound' else None)
            matrices.append({'dataset': dataset, 'recipe': recipe, 'jobs': len(plan['jobs']), 'seeds': seeds})
    with tempfile.TemporaryDirectory(prefix='dasp-publication-check-') as existing:
        result = subprocess.run([sys.executable, str(ROOT / 'experiments/run_validated.py'), '--dataset', 'ks50',
                                 '--recipe', 'dual', '--run-dir', existing], text=True, capture_output=True, cwd=ROOT)
        assert result.returncode != 0 and 'FileExistsError' in result.stderr, 'Existing run must be protected before data/GPU access'
        assert not list(Path(existing).iterdir()), 'Existing run directory changed'
    return {'date': '2026-12-07', 'complete': True, 'scope': 'offline publication checks; no new GPU evaluations',
            'archive_files': checked_files, 'archive_bytes': checked_bytes, 'frozen_runtime_files': len(frozen),
            'complete_evaluation_files_in_main': result_files, 'scored_instances_in_main': instances,
            'batches_in_main': batches, 'optimizer_steps_in_main': updates,
            'raw_counts_match_predictions_and_summaries': True, 'historical_archive_sha_match': True,
            'runtime_matches_frozen_source_lf_only': True, 'existing_output_directory_protected': True,
            'dry_run_matrices': matrices, 'key_results_percent': comparison}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args()
    report = verify()
    if args.write_report:
        (ROOT / 'docs/publication-validation-20261207.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
