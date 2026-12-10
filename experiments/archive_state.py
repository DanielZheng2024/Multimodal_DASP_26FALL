"""Seal audited state-LR results locally; raw roadmap copies are not for Git."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def main(run, cpu_only=False, results_only=False):
    analysis = json.loads((run / 'analysis.json').read_text())
    assert analysis['complete'] and analysis['audit']['development_decision_recomputed']
    assert not (run / 'artifact-manifest.json').exists()
    assert not list(run.rglob('*.partial.json'))
    if cpu_only:
        # A restarted CPU-only server cannot report the experiment-time GPU state.
        # Check surviving evaluators directly without initializing CUDA or querying a GPU.
        active = []
        for proc in Path('/proc').glob('[0-9]*/cmdline'):
            try:
                argv = proc.read_bytes().split(b'\0')
            except (FileNotFoundError, PermissionError, ProcessLookupError):
                continue
            if str(run).encode() in argv and any(
                Path(arg.decode(errors='replace')).name in ('run_state.py', 'evaluate_state.py', 'smoke_state.py')
                for arg in argv):
                active.append(proc.parent.name)
        assert not active, 'An evaluator/controller is still active: ' + str(active)
        gpu_processes, gpu_information = None, None
    else:
        gpu_processes = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True)
        assert not gpu_processes.strip(), 'Wait until evaluation has exited before sealing'
        gpu_information = subprocess.check_output(['nvidia-smi'], text=True)
    versions = {}
    for name in ('torch', 'torchvision', 'torchaudio', 'numpy', 'scipy', 'pillow', 'timm', 'soundfile', 'yacs'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    write_json(run / 'environment.json', {'python': sys.version, 'platform': platform.platform(),
        'versions': versions, 'gpu': gpu_information, 'gpu_processes': gpu_processes,
        'collected_utc': datetime.now(timezone.utc).isoformat(), 'cpu_only_archival': cpu_only,
        'observation_scope': 'Post-run archival environment; not a new GPU measurement or evaluation.'})
    for name in ('analyze_state.py', 'archive_state.py', 'RUN_STATE.md', 'analyze_plus.py'):
        shutil.copy2(ROOT / 'experiments' / name, run / 'code' / name)
    previous = ROOT / 'logs/p5-unified-20261209T111558Z/generated-media-manifest.json'
    old = {r['path']: r for r in json.loads(previous.read_text())}
    if results_only:
        write_json(run / 'media-regression-audit.json', {'complete': False, 'performed': False,
            'reason': 'Code/results-only collection; external media cache was not rehashed.',
            'previous_manifest_sha256': digest(previous), 'previous_generated_images': len(old)})
    else:
        media = sorted((ROOT / 'cache/phase3-media').rglob('*.jpg'))
        def record(path):
            return {'path': path.relative_to(ROOT).as_posix(), 'size': path.stat().st_size, 'sha256': digest(path)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            media_rows = list(pool.map(record, media))
        current = {r['path']: r for r in media_rows}
        for path, info in old.items():
            assert current[path] == info, path
        write_json(run / 'generated-media-manifest.json', media_rows)
        write_json(run / 'media-regression-audit.json', {'complete': True, 'performed': True,
            'previous_manifest_sha256': digest(previous), 'prior_generated_images_unchanged': len(old),
            'current_generated_images': len(current), 'new_generated_images': len(current)-len(old)})
    def excluded(path):
        return path.name == 'pid' or path.name.endswith('-pid') or path.suffix in ('.so', '.pth', '.pyc')
    files = sorted(p for p in run.rglob('*') if p.is_file() and not excluded(p))
    rows = [{'path': p.relative_to(run).as_posix(), 'size': p.stat().st_size, 'sha256': digest(p)} for p in files]
    write_json(run / 'artifact-manifest.json', {'complete': True, 'run_id': run.name,
        'sealed_utc': datetime.now(timezone.utc).isoformat(), 'matrix_complete': analysis['audit']['matrix_complete'],
        'media_cache_reverified': not results_only,
        'files': rows, 'omissions': 'Process handles, compiled binaries, datasets and weights.',
        'publication_notice': 'Local archive includes private roadmap text; publish only files allowed by the separate Git publication manifest.'})
    archive = run.with_suffix('.tar.gz')
    assert not archive.exists()
    with tarfile.open(archive, 'w:gz') as tar:
        for path in [*files, run / 'artifact-manifest.json']:
            tar.add(path, arcname=str(Path(run.name) / path.relative_to(run)), recursive=False)
    for row in rows:
        path = run / row['path']
        assert path.stat().st_size == row['size'] and digest(path) == row['sha256']
    record = {'archive': str(archive), 'sha256': digest(archive), 'bytes': archive.stat().st_size,
              'manifest_sha256': digest(run / 'artifact-manifest.json'), 'files': len(rows)+1}
    write_json(Path(str(archive) + '.json'), record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--cpu-only', action='store_true',
                        help='Archive after a CPU-only restart without querying or initializing a GPU.')
    parser.add_argument('--results-only', action='store_true',
                        help='Collect code/results and disclose that the external media cache is not rehashed.')
    args = parser.parse_args()
    main(args.run.resolve(), args.cpu_only, args.results_only)
