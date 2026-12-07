"""Run the published dual/LN recipes with the exact measured implementation.

The parent process uses only the standard library. --dry-run lists the matrix
without importing PyTorch, writing outputs, or checking for private data.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'experiments/results/ks50-dual-continual-20261206T123608Z'
MATCHED = {'plastic_lr': 1, 'plastic_lrs': {'a': 1, 'v': 4}}
RECIPES = {
    'dual': ['source', 'baseline', 'plastic_lr4', 'pta', 'dual_lr4'],
    'ln': ['source', 'baseline', 'plastic_lr4', 'plastic_modality_lr', 'ln4_p3_modality_lr'],
}


def digest(path, normalize=False):
    if normalize:
        return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def make_plan(args):
    seeds = args.seeds or ([1, 2, 3] if args.dataset == 'ks50' and args.recipe == 'ln' else [1])
    if any(s < 1 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be distinct positive integers')
    phase = 'closure_confirm' if args.recipe == 'ln' else ('dual_confirm' if args.dataset == 'ks50' else 'vgg_confirm')
    return {
        'dataset': args.dataset, 'recipe': args.recipe, 'phase': phase,
        'severity': 5, 'batch_size': 64, 'steps': 1, 'split': 'holdout',
        'prediction_order': 'score before the current batch update',
        'reset': 'model and optimizer reset for each condition',
        'vgg_amp_initial_scale': 4096 if args.dataset == 'vggsound' else None,
        'jobs': [{'seed': seed, 'variant': variant} for seed in seeds for variant in RECIPES[args.recipe]],
    }


def verify_inputs(dataset):
    manifest = json.loads((ROOT / 'docs/validated-runtime.json').read_text(encoding='utf-8'))
    checked = {}
    for relative, expected in manifest['files'].items():
        actual = digest(ROOT / relative, normalize=expected['normalize_lf'])
        if actual != expected['sha256']:
            raise ValueError(f'Frozen runtime changed: {relative}')
        checked[relative] = actual
    protocol = json.loads((ARCHIVE / 'protocol.json').read_text(encoding='utf-8'))
    checkpoint = 'ckpt/cav-mae-ft-' + ('ks50' if dataset == 'ks50' else 'vgg') + '.pth'
    actual = digest(ROOT / checkpoint)
    if actual != protocol['hashes'][checkpoint]:
        raise ValueError(f'Checkpoint differs from measured experiment: {checkpoint}')
    checked[checkpoint] = actual
    for relative in ['thresholds-' + dataset + '.json', 'protocol.json']:
        checked['reference/' + relative] = digest(ARCHIVE / relative)
    return checked


def worker(args):
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'experiments'))
    # Bind the archived glass helper to this checkout before the frozen loader
    # reaches its historical /workspace/DASP/prep import path.
    support = ROOT / 'experiments/support/fast_glass.py'
    spec = importlib.util.spec_from_file_location('fast_glass', support)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['fast_glass'] = module
    import evaluate_phase3 as evaluator
    if args.dataset == 'vggsound':
        from phase3_amp_entry import install
        install()
    evaluator.VARIANTS['plastic_modality_lr'] = MATCHED
    # Keep the frozen algorithm and evaluator unchanged; expose only the chosen
    # recipe and its controls through the public entry point.
    if args.variant not in RECIPES[args.recipe]:
        raise ValueError('Variant is outside this published recipe')
    plan = make_plan(args)
    evaluator.evaluate(args.run_dir.resolve(), args.dataset, plan['phase'], args.seed, args.variant)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['ks50', 'vggsound'], required=True)
    parser.add_argument('--recipe', choices=RECIPES, required=True)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--variant', help=argparse.SUPPRESS)
    parser.add_argument('--seed', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = make_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    if args.run_dir is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        args.run_dir = ROOT / 'logs' / f'validated-{args.dataset}-{args.recipe}-{stamp}'
    args.run_dir = args.run_dir.resolve()
    if args.worker:
        if args.seed is None or args.variant is None:
            parser.error('--worker requires --seed and --variant')
        worker(args)
        return
    if args.run_dir.exists():
        raise FileExistsError(f'Choose a new output directory: {args.run_dir}')
    if not (ROOT / 'experiments/support/glass_kernel.so').is_file():
        raise FileNotFoundError('Build experiments/support/glass_kernel.so as described in docs/VALIDATED_RESULTS.md')
    checked = verify_inputs(args.dataset)
    args.run_dir.mkdir(parents=True)
    shutil.copyfile(ARCHIVE / ('thresholds-' + args.dataset + '.json'),
                    args.run_dir / ('thresholds-' + args.dataset + '.json'))
    plan.update(created_utc=datetime.now(timezone.utc).isoformat(), input_sha256=checked,
                runner_sha256=digest(__file__), reference_archive=str(ARCHIVE),
                media='existing corruptions are reused; missing corruptions use the frozen deterministic loader')
    save(args.run_dir / 'protocol.json', plan)
    env = dict(os.environ, OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    completed = []
    for job in plan['jobs']:
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
                   '--dataset', args.dataset, '--recipe', args.recipe,
                   '--run-dir', str(args.run_dir), '--seed', str(job['seed']), '--variant', job['variant']]
        log = args.run_dir / f"{args.dataset}-{plan['phase']}-{job['seed']}-{job['variant']}.log"
        save(args.run_dir / 'status.json', {'state': 'running', 'completed': completed, 'active': job, 'argv': command})
        with log.open('w', encoding='utf-8') as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            save(args.run_dir / 'status.json', {'state': 'failed', 'completed': completed, 'failed': job,
                                               'exit_code': result.returncode, 'log': log.name})
            raise SystemExit(f"Evaluation failed; inspect {log}")
        output = log.with_suffix('.json')
        measured = json.loads(output.read_text(encoding='utf-8'))
        if not measured.get('complete'):
            raise ValueError(f'Incomplete result: {output}')
        completed.append({**job, 'file': output.name, 'sha256': digest(output), 'summary': measured['summary']})
        print(json.dumps(completed[-1]), flush=True)
    save(args.run_dir / 'status.json', {'state': 'complete', 'completed': completed})
    print(f'COMPLETE {args.run_dir}')


if __name__ == '__main__':
    main()
