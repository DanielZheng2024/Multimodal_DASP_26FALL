"""Verify compact published evidence, frozen runtime and commands using CPU only.

Raw predictions and historical research tools are preserved at the immutable
archive commit in docs/repository-layout.json, rather than loaded by this check.
"""
import argparse
import ast
from collections import defaultdict
import csv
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
    layout = read(ROOT / 'docs/repository-layout.json')
    evidence_bytes = 0
    for relative, record in layout['retained_artifacts'].items():
        path = ROOT / relative
        assert path.stat().st_size == record['bytes'], relative
        assert digest(path) == record['sha256'], relative
        evidence_bytes += record['bytes']

    runtimes = {}
    for name in ('validated-runtime.json', 'validated-state-runtime.json'):
        manifest = read(ROOT / 'docs' / name)
        for relative, record in manifest['files'].items():
            path = ROOT / relative
            assert digest(path, record['normalize_lf']) == record['sha256'], relative
            if path.suffix == '.py':
                ast.parse(path.read_text(encoding='utf-8'), filename=relative)
        runtimes[name] = len(manifest['files'])
    runtime = read(ROOT / 'docs/validated-state-runtime.json')
    protocol = read(RUN / 'protocol.json')
    for dataset, suffix in [('ks50', 'ks50'), ('vggsound', 'vgg')]:
        assert runtime['checkpoints'][dataset] == protocol['input_sha256'][
            f'/workspace/DASP-roadmap-20261206/ckpt/cav-mae-ft-{suffix}.pth']
    # Guard against removing an imported experimental module during cleanup.
    modules = {p.stem for p in (ROOT / 'experiments').glob('*.py')}
    old_modules = {Path(p).stem for p in layout['removed_research_files']
                   if p.startswith('experiments/') and p.endswith('.py')}
    for path in (ROOT / 'experiments').rglob('*.py'):
        if 'results' in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            imports = ([node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module else
                       [n.name.split('.')[0] for n in node.names] if isinstance(node, ast.Import) else [])
            assert not (set(imports) & (old_modules - modules)), (path, imports)

    status, analysis = read(RUN / 'status.json'), read(RUN / 'analysis.json')
    audit = analysis['audit']
    assert status['state'] == 'complete' and len(status['jobs']) == 37
    assert analysis['complete'] and audit['matrix_complete'] and not audit['missing_evaluations']

    def key(row):
        return (row['dataset'], row['phase'], int(row['seed']), row['variant'], int(row['severity']))

    groups = defaultdict(list)
    with (RUN / 'results.csv').open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            n, correct = int(row['n']), int(row['correct'])
            assert 0 <= correct <= n and n > 0
            assert abs(100 * correct / n - float(row['accuracy_pct'])) < 1e-10
            groups[key(row)].append(row)
    summaries = {key(row): row for row in analysis['summaries']}
    jobs = {key(job): job for job in status['jobs']}
    assert groups.keys() == summaries.keys() == jobs.keys()
    counts = {'evaluations': len(groups), 'conditions': 0, 'instances': 0, 'batches': 0, 'optimizer_steps': 0}
    scores = defaultdict(list)
    conditions = {'clean', *('audio_' + x for x in ('gaussian_noise', 'traffic', 'rain')),
                  *('video_' + x for x in ('gaussian_noise', 'glass_blur', 'fog')),
                  *('dual_' + a + '_' + v for a in ('gaussian_noise', 'traffic', 'rain')
                    for v in ('gaussian_noise', 'glass_blur', 'fog'))}
    for identity, rows in groups.items():
        job, summary = jobs[identity], summaries[identity]
        assert job['state'] == 'complete' and job['exit_code'] == 0
        assert len(rows) == 16 and {r['condition'] for r in rows} == conditions
        counts['conditions'] += len(rows)
        counts['instances'] += sum(int(r['n']) for r in rows)
        counts['batches'] += sum(int(r['batches']) for r in rows)
        counts['optimizer_steps'] += sum(int(r['steps']) for r in rows)
        for group, prefixes in [('dual', ('dual_',)), ('single', ('audio_', 'video_')),
                                ('audio', ('audio_',)), ('video', ('video_',))]:
            mean = statistics.mean(int(r['correct']) / int(r['n']) for r in rows if r['condition'].startswith(prefixes))
            assert abs(mean - summary[group + '_mean']) < 1e-12
            if job['phase'] == 'state_confirm_s5':
                scores[job['dataset'] + '/' + job['variant'] + '/' + group].append(mean * 100)
    assert all(value == audit[name] for name, value in counts.items()), (counts, audit)

    runner, plans, public_jobs = ROOT / 'experiments/run_validated.py', [], set()
    for dataset in ('ks50', 'vggsound'):
        for severity in (3, 4, 5):
            plan = json.loads(subprocess.check_output([sys.executable, '-S', str(runner), '--recipe', 'final',
                '--dataset', dataset, '--severity', str(severity), '--dry-run'], text=True, cwd=ROOT))
            plans.append(plan)
            public_jobs.update((dataset, plan['phase'], j['seed'], j['variant'], severity) for j in plan['jobs'])
        for recipe in ('dual', 'ln'):
            plan = json.loads(subprocess.check_output([sys.executable, '-S', str(runner), '--recipe', recipe,
                '--dataset', dataset, '--dry-run'], text=True, cwd=ROOT))
            variants = {'source', 'baseline', 'plastic_lr4', 'pta', 'dual_lr4'} if recipe == 'dual' else {
                'source', 'baseline', 'plastic_lr4', 'plastic_modality_lr', 'ln4_p3_modality_lr'}
            seeds = (1, 2, 3) if (dataset, recipe) == ('ks50', 'ln') else (1,)
            assert {(j['seed'], j['variant']) for j in plan['jobs']} == {(s, v) for s in seeds for v in variants}
            plans.append(plan)
    assert public_jobs == {k for k in jobs if k[1] != 'state_dev_s5'} and len(public_jobs) == 31
    with tempfile.TemporaryDirectory(prefix='dasp-publication-') as directory:
        output = Path(directory) / 'unused'
        custom = json.loads(subprocess.check_output([sys.executable, '-S', str(runner), '--recipe', 'final',
            '--dataset', 'vggsound', '--seeds', '7', '--run-dir', str(output), '--dry-run'], text=True, cwd=ROOT))
        assert not output.exists() and {j['seed'] for j in custom['jobs']} == {7}
        plans.append(custom)
        failed = subprocess.run([sys.executable, '-S', str(runner), '--recipe', 'final', '--dataset', 'ks50',
                                '--run-dir', directory], capture_output=True, text=True, cwd=ROOT)
        assert failed.returncode and 'FileExistsError' in failed.stderr and not list(Path(directory).iterdir())
    for extra in (['--recipe', 'dual', '--severity', '3'], ['--recipe', 'final', '--seeds', '1', '1']):
        failed = subprocess.run([sys.executable, '-S', str(runner), '--dataset', 'ks50', '--dry-run', *extra],
                                capture_output=True, text=True, cwd=ROOT)
        assert failed.returncode and 'ValueError' in failed.stderr
    dispatches = verify_dispatch(plans)
    from baseline.verify_results import DEFAULT, verify as verify_baseline
    baseline = verify_baseline(DEFAULT)
    return {'date': '2026-12-11', 'complete': True,
            'scope': 'CPU-only checks of retained summary evidence, frozen runtime and public dispatcher',
            'archive_commit': layout['archive_commit'],
            'retained_artifact_files': len(layout['retained_artifacts']), 'retained_artifact_bytes': evidence_bytes,
            'frozen_runtime_files': runtimes, 'summary_counts': counts, 'summary_means_match_analysis': True,
            'raw_predictions_recomputed': False, 'media_cache_reverified': False, 'new_gpu_evaluations': False,
            'public_jobs_match_31_measured_confirmation_and_expansion_jobs': True,
            'worker_dispatch_checks_with_stubbed_model_boundary': dispatches,
            'existing_outputs_protected': True, 'dry_run_without_site_packages': True,
            'baseline_summary_verified': baseline['all_checks_passed'],
            'severity5_three_seed_means_percent': {k: statistics.mean(v) for k, v in scores.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-report', action='store_true')
    args = parser.parse_args()
    report = verify()
    if args.write_report:
        (ROOT / 'docs/repository-validation-20261211.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
