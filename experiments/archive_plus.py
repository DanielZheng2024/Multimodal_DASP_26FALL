"""Seal completed P5 records and create an independently verifiable archive."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

import phase3_data as data


def main(run):
    audit = json.loads((run / 'analysis.json').read_text())
    assert audit['complete']
    completion = json.loads((run / 'final-audit.json').read_text())
    assert completion['complete'] and completion['all_development_decisions_recomputed']
    for name in ('vgg-a4v1', 'vgg-size-threshold'):
        supplement = run / name
        if (supplement / 'protocol.json').exists():
            assert json.loads((supplement / 'status.json').read_text())['state'] == 'complete'
            assert json.loads((supplement / 'analysis.json').read_text())['complete']
    assert not (run / 'artifact-manifest.json').exists()
    assert not list(run.rglob('*.partial.json'))
    versions = {}
    for name in ('torch', 'torchvision', 'torchaudio', 'numpy', 'scipy', 'pillow', 'timm', 'soundfile', 'yacs'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    data.write_json(run / 'environment.json', {'python': sys.version, 'platform': platform.platform(),
        'versions': versions, 'gpu': subprocess.check_output(['nvidia-smi'], text=True),
        'gpu_processes': subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv'], text=True)})
    for name in ('analyze_plus.py', 'archive_plus.py', 'diagnose_plus_thresholds.py',
                 'audit_plus_completion.py', 'RUN_PLUS.md'):
        shutil.copy2(data.ROOT / 'experiments' / name, run / 'code' / name)
    media = sorted((data.ROOT / 'cache/phase3-media').rglob('*.jpg'))
    def media_record(path):
        return {'path': str(path.relative_to(data.ROOT)), 'size': path.stat().st_size, 'sha256': data.digest(path)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        media_rows = list(pool.map(media_record, media))
    data.write_json(run / 'generated-media-manifest.json', media_rows)
    previous = data.ROOT / 'logs/ks50-dual-continual-20261206T123608Z/generated-media-manifest.json'
    old_media = json.loads(previous.read_text())
    current_media = {r['path'].removeprefix('cache/phase3-media/'): r for r in media_rows}
    for relative, old in old_media['files'].items():
        assert relative in current_media, relative
        now = current_media[relative]
        assert now['sha256'] == old['sha256'] and now['size'] == old['bytes'], relative
    data.write_json(run / 'media-regression-audit.json', {
        'complete': True, 'previous_manifest_sha256': data.digest(previous),
        'prior_generated_images_unchanged': len(old_media['files']),
        'current_generated_images': len(media_rows)})
    def excluded(path):
        return path.name == 'pid' or path.name.endswith('-pid') or path.suffix in ('.so', '.pth', '.pyc')
    files = sorted(p for p in run.rglob('*') if p.is_file() and not excluded(p))
    rows = [{'path': str(p.relative_to(run)), 'size': p.stat().st_size, 'sha256': data.digest(p)} for p in files]
    manifest = {'complete': True, 'sealed_utc': datetime.now(timezone.utc).isoformat(),
                'run_id': run.name, 'files': rows, 'omissions': 'Process handles, compiled binaries, datasets and model weights.',
                'generated_media_files': len(media_rows)}
    data.write_json(run / 'artifact-manifest.json', manifest)
    archive = run.with_suffix('.tar.gz')
    assert not archive.exists()
    with tarfile.open(archive, 'w:gz') as tar:
        for p in [*files, run / 'artifact-manifest.json']:
            tar.add(p, arcname=str(Path(run.name) / p.relative_to(run)), recursive=False)
    for r in rows:
        p = run / r['path']
        assert p.stat().st_size == r['size'] and data.digest(p) == r['sha256'], p
    record = {'archive': str(archive), 'sha256': data.digest(archive), 'bytes': archive.stat().st_size,
              'manifest_sha256': data.digest(run / 'artifact-manifest.json'), 'files': len(rows)+1}
    data.write_json(Path(str(archive) + '.json'), record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
