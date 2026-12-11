"""CPU-only checks of final evidence, frozen sources and the public dispatcher.

No model imports, checkpoints, media cache reads or new GPU measurements.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments/results/state-step-20261209T165551Z'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path, normalize=False):
    value = path.read_bytes()
    return hashlib.sha256(value.replace(b'\r\n', b'\n') if normalize else value).hexdigest()


def verify_dispatch(plans):
    spec = importlib.util.spec_from_file_location('public_runner_check', ROOT / 'experiments/run_validated.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    calls = []
    evaluator = ModuleType('evaluate_phase3')
    evaluator.VARIANTS = {}
    evaluator.evaluate = lambda *args: calls.append(('evaluate', args))
    state = ModuleType('evaluate_state')
    state.install = lambda *args: calls.append(('state_install', args))
    amp = ModuleType('phase3_amp_entry')
    amp.install = lambda: calls.append(('legacy_amp', ()))
    # Stub only the model/native-library boundary. Exercise the real public
    # worker's argument validation, adapter selection and evaluation call.
    fake_spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module: None))
    paths = sys.path[:]
    try:
        with patch.dict(sys.modules, {'evaluate_phase3': evaluator, 'evaluate_state': state,
                                     'phase3_amp_entry': amp}), \
                patch.object(runner.importlib.util, 'spec_from_file_location', return_value=fake_spec), \
                patch.object(runner.importlib.util, 'module_from_spec', return_value=ModuleType('fast_glass')):
            count = 0
            for plan in plans:
                for job in plan['jobs']:
                    calls.clear()
                    args = SimpleNamespace(dataset=plan['dataset'], recipe=plan['recipe'],
                                           severity=plan['severity'], seeds=sorted({j['seed'] for j in plan['jobs']}),
                                           seed=job['seed'], variant=job['variant'], run_dir=RUN)
                    runner.worker(args)
                    expected = [('state_install', (RUN.resolve(), args.dataset, args.severity))] if args.recipe == 'final' else (
                        [('legacy_amp', ())] if args.dataset == 'vggsound' else [])
                    expected.append(('evaluate', (RUN.resolve(), args.dataset, plan['phase'], args.seed, args.variant)))
                    assert calls == expected, (args, calls)
                    count += 1
    finally:
        sys.path[:] = paths
    return count


def verify():
    files = total_bytes = 0
    for suffix in ('p5', 'state'):
        publication = read(ROOT / f'docs/publication-20261210-{suffix}.json')
        for record in publication['published_files']:
            path = ROOT / record['path']
            assert path.stat().st_size == record['size'], path
            assert digest(path) == record['sha256'], path
            files += 1
            total_bytes += record['size']
        assert digest(ROOT / 'experiments/results' / publication['run_id'] / 'artifact-manifest.json') == publication['original_manifest_sha256']

    runtime = read(ROOT / 'docs/validated-state-runtime.json')
    for relative, record in runtime['files'].items():
        path = ROOT / relative
        assert digest(path, record['normalize_lf']) == record['sha256'], relative
        reference = ROOT / record['reference']
        if reference.is_file():
            assert digest(reference, record['normalize_lf']) == record['sha256'], relative
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8'), filename=relative)
    for name in ('run_validated.py', 'verify_final_publication.py'):
        ast.parse((ROOT / 'experiments' / name).read_text(encoding='utf-8'), filename=name)
    protocol = read(RUN / 'protocol.json')
    for dataset, suffix in [('ks50', 'ks50'), ('vggsound', 'vgg')]:
        assert runtime['checkpoints'][dataset] == protocol['input_sha256'][
            f'/workspace/DASP-roadmap-20261206/ckpt/cav-mae-ft-{suffix}.pth']

    status, audit = read(RUN / 'status.json'), read(RUN / 'analysis.json')['audit']
    assert status['state'] == 'complete' and len(status['jobs']) == 37
    assert audit['matrix_complete'] and not audit['missing_evaluations']
    counts = {'evaluations': 0, 'conditions': 0, 'instances': 0, 'batches': 0, 'optimizer_steps': 0}
    scores = {}
    measured_jobs = set()
    for job in status['jobs']:
        assert job['state'] == 'complete' and job['exit_code'] == 0
        result = read(RUN / (job['label'] + '.json'))
        assert result['complete'] and result['severity'] == job['severity']
        counts['evaluations'] += 1
        for row in result['rows'].values():
            assert row['n'] == len(row['ids']) == len(set(row['ids'])) == len(row['labels']) == len(row['predictions'])
            assert row['correct'] == sum(p == y for p, y in zip(row['predictions'], row['labels']))
            assert row['n'] == sum(b['n'] for b in row['batches'])
            assert row['correct'] == sum(b['correct'] for b in row['batches'])
            counts['conditions'] += 1
            counts['instances'] += row['n']
            for batch in row['batches']:
                assert batch['optimizer_steps'] == batch.get('expected_optimizer_steps', 0)
                counts['batches'] += 1
                counts['optimizer_steps'] += batch['optimizer_steps']
        for group, prefixes in [('dual', ('dual_',)), ('single', ('audio_', 'video_')),
                                ('audio', ('audio_',)), ('video', ('video_',))]:
            value = statistics.mean(row['correct'] / row['n'] for key, row in result['rows'].items() if key.startswith(prefixes))
            assert abs(value - result['summary'][group + '_mean']) < 1e-12
            if job['phase'] == 'state_confirm_s5':
                key = job['dataset'] + '/' + job['variant'] + '/' + group
                scores.setdefault(key, []).append(value * 100)
        if job['phase'] != 'state_dev_s5':
            measured_jobs.add((job['dataset'], job['phase'], job['seed'], job['variant'], job['severity']))
    assert all(counts[key] == audit[key] for key in counts), (counts, audit)

    plans, public_jobs = [], set()
    runner = ROOT / 'experiments/run_validated.py'
    for dataset in ('ks50', 'vggsound'):
        for severity in (3, 4, 5):
            plan = json.loads(subprocess.check_output([sys.executable, '-S', str(runner), '--recipe', 'final',
                '--dataset', dataset, '--severity', str(severity), '--dry-run'], text=True, cwd=ROOT))
            plans.append(plan)
            for job in plan['jobs']:
                public_jobs.add((dataset, plan['phase'], job['seed'], job['variant'], severity))
    assert public_jobs == measured_jobs and len(public_jobs) == 31, (public_jobs ^ measured_jobs)
    with tempfile.TemporaryDirectory(prefix='dasp-final-publication-') as directory:
        output = Path(directory) / 'dry-run-output'
        subprocess.check_output([sys.executable, '-S', str(runner), '--recipe', 'final', '--dataset', 'ks50',
                                 '--seeds', '7', '--run-dir', str(output), '--dry-run'], cwd=ROOT)
        assert not output.exists(), 'Dry run must not create outputs'
        rejected = subprocess.run([sys.executable, '-S', str(runner), '--recipe', 'final', '--dataset', 'ks50',
                                   '--run-dir', directory], capture_output=True, text=True, cwd=ROOT)
        assert rejected.returncode and 'FileExistsError' in rejected.stderr
        assert not list(Path(directory).iterdir()), 'Existing outputs must be preserved'
    for extra in (['--recipe', 'dual', '--severity', '3'], ['--recipe', 'final', '--seeds', '1', '1']):
        rejected = subprocess.run([sys.executable, '-S', str(runner), '--dataset', 'ks50', '--dry-run', *extra],
                                  capture_output=True, text=True, cwd=ROOT)
        assert rejected.returncode and 'ValueError' in rejected.stderr
    # Include previous recipes and nondefault seeds in the dispatch checks.
    for recipe, dataset in [('dual', 'ks50'), ('ln', 'vggsound'), ('final', 'vggsound')]:
        plans.append(json.loads(subprocess.check_output([sys.executable, '-S', str(runner), '--recipe', recipe,
            '--dataset', dataset, '--seeds', '7', '--dry-run'], text=True, cwd=ROOT)))
    dispatched = verify_dispatch(plans)
    return {'date': '2026-12-11', 'complete': True,
            'scope': 'CPU-only publication, source, prediction and dispatch checks; no GPU rerun',
            'archive_files': files, 'archive_bytes': total_bytes, 'frozen_runtime_files': len(runtime['files']),
            'counts': counts, 'public_jobs_match_31_measured_confirmation_and_expansion_jobs': True,
            'worker_dispatch_checks_with_stubbed_model_boundary': dispatched,
            'dry_run_without_site_packages': True, 'existing_outputs_protected': True,
            'media_cache_reverified': False,
            'severity5_three_seed_means_percent': {key: statistics.mean(value) for key, value in scores.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args()
    report = verify()
    if args.write_report:
        (ROOT / 'docs/publication-validation-20261211.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
