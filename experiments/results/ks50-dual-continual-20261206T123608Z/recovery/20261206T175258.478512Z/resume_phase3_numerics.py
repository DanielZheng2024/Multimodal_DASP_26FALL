"""Resume all frozen controllers with a documented common VGGSound AMP scale."""
import ast
from datetime import datetime, timezone
import difflib
import json
from pathlib import Path
import shutil
import sys

import resume_phase3 as resume

data = resume.data
read = resume.read


def numeric_argv(argv):
    argv = list(argv)
    target = argv[2]
    needs = target == 'experiments/evaluate_phase3_vgg_ln.py'
    if target == 'experiments/evaluate_phase3.py' and '--dataset' in argv:
        needs = argv[argv.index('--dataset') + 1] == 'vggsound' and argv[argv.index('--variant') + 1] != 'source'
    return [*argv[:2], 'experiments/phase3_amp_entry.py', *argv[2:]] if needs else argv


def prepare(run):
    status = read(run / 'status.json')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    archive = run / 'recovery' / stamp
    archive.mkdir(parents=True, exist_ok=False)
    for name in ('status.json', 'exit-code'):
        if (run / name).exists():
            shutil.copy2(run / name, archive / name)
    prior, interrupted = [], []
    for job in status['jobs']:
        retry = job['state'] == 'running' or (job['state'] == 'failed' and job['label'] == 'vggsound-vgg_transfer-1-baseline')
        if retry:
            interrupted.append(job)
            for suffix in ('.json', '.partial.json', '.log'):
                path = run / (job['label'] + suffix)
                if path.exists():
                    path.rename(archive / path.name)
        else:
            assert job['state'] == 'complete', job
            prior.append(job)
    stable = {p.name: data.digest(p) for p in run.glob('*.json')
              if p.name != 'status.json' and not p.name.endswith('.partial.json')}
    note = {'created_utc': datetime.now(timezone.utc).isoformat(),
            'reason': 'Common VGGSound AMP initial scale 4096 after reproduced overflow; frozen method, LR and selection unchanged.',
            'interrupted_jobs': interrupted, 'preserved_sha256': stable,
            'resumer_sha256': data.digest(__file__),
            'prior_completed_job_seconds': sum(j.get('seconds', 0) for j in prior)}
    data.write_json(archive / 'recovery.json', note)
    shutil.copy2(__file__, archive / Path(__file__).name)
    status.update(state='running', jobs=prior, recovery_directory=str(archive.relative_to(run)))
    status.pop('error', None)
    return status, archive, stable


original_dispatch = resume.dispatch


def dispatch(run, status, script, args, label, critical=True):
    original = [sys.executable, '-u', 'experiments/' + script, *args]
    actual = numeric_argv(original)
    if actual != original:
        return original_dispatch(run, status, 'phase3_amp_entry.py', original[2:], label, critical)
    return original_dispatch(run, status, script, args, label, critical)


def preserve_completed_recoveries(parent):
    for folder in (parent, parent / 'pair-audit'):
        for path in (folder / 'recovery').glob('*/recovery.json'):
            note = read(path)
            assert all(data.digest(folder / name) == sha for name, sha in note['preserved_sha256'].items())
            target = path.parent / 'verification.json'
            if not target.exists():
                data.write_json(target, {'complete': True, 'preserved_files': len(note['preserved_sha256']),
                    'scope': 'Preservation of completed files verified before numerical recovery; previous controller stopped at the new VGG reference.',
                    'finished_utc': datetime.now(timezone.utc).isoformat()})


def wrap_argv_assignments(source):
    lines = source.splitlines(True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    replacements = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List) and any(
                isinstance(target, ast.Name) and target.id in ('argv', 'args') for target in node.targets):
            value = node.value
            start = offsets[value.lineno - 1] + value.col_offset
            stop = offsets[value.end_lineno - 1] + value.end_col_offset
            replacements.append((start, stop))
    for start, stop in sorted(replacements, reverse=True):
        source = source[:start] + 'numeric_argv(' + source[start:stop] + ')' + source[stop:]
    return source


def auxiliary(parent, folder, script):
    run = parent / folder
    if read(run / 'status.json')['state'] == 'complete':
        return
    status, archive, stable = prepare(run)
    source = (run / 'code' / script).read_text()
    assert source == (data.ROOT / 'experiments' / script).read_text()
    module = ast.parse(source)
    main = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    attempt = next(node for node in main.body if isinstance(node, ast.Try))
    lines = source.splitlines(True)
    prefix = """    parent=Path(directory).resolve();root=parent.parents[1];run=parent/RESUME_FOLDER
    protocol=read(run/'protocol.json');status=RESUME_STATUS
    names=protocol.get('variants',[]);jobs=protocol.get('jobs',[])
"""
    transformed = ''.join(lines[:main.body[0].lineno - 1]) + prefix + ''.join(lines[attempt.lineno - 1:])
    transformed = wrap_argv_assignments(transformed)
    (archive / script).write_text(transformed)
    (archive / 'controller.diff').write_text(''.join(difflib.unified_diff(
        source.splitlines(True), transformed.splitlines(True), fromfile='frozen/' + script, tofile='resumed/' + script)))
    namespace = {'__name__': 'phase3_aux_recovery', '__file__': str(data.ROOT / 'experiments' / script),
                 'RESUME_FOLDER': folder, 'RESUME_STATUS': status, 'numeric_argv': numeric_argv}
    exec(compile(transformed, str(archive / script), 'exec'), namespace)
    original_write = namespace['write']

    def write(path, value):
        path = Path(path)
        if path.parent == run and path.name in stable:
            assert read(path) == value, path
            return
        original_write(path, value)

    namespace['write'] = write
    namespace['main'](str(parent))
    assert all(data.digest(run / name) == sha for name, sha in stable.items())
    data.write_json(archive / 'verification.json', {'complete': True, 'preserved_files': len(stable),
                    'finished_utc': datetime.now(timezone.utc).isoformat()})


def main(directory):
    parent = Path(directory).resolve()
    resume.verify(parent)
    probe = read(parent / 'vgg-amp-smoke.json')
    assert probe['complete']
    assert probe['wrapper_sha256'] == data.digest(data.ROOT / 'experiments/phase3_amp_entry.py')
    assert not (parent / 'vgg-numerics-protocol.json').exists()
    data.write_json(parent / 'vgg-numerics-protocol.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'policy': probe['policy'],
        'parent_protocol_sha256': data.digest(parent / 'protocol.json'),
        'scope': 'All adapting VGGSound references/candidates, including PTA, continual and the fixed LN transfer. KS50 settings unchanged.',
        'source_reuse': 'Completed Source predictions and clean-only thresholds are pure forward passes and independent of GradScaler.',
        'method_and_evaluator': 'Original frozen files unchanged; execution wrapper records the numeric policy in every VGG adaptation output.',
        'wrapper_sha256': probe['wrapper_sha256'], 'smoke_sha256': data.digest(parent / 'vgg-amp-smoke.json'),
        'resumer_sha256': data.digest(__file__),
        'failed_log_sha256': data.digest(parent / 'vggsound-vgg_transfer-1-baseline.log')})
    preserve_completed_recoveries(parent)
    resume.prepare = prepare
    resume.dispatch = dispatch
    resume.run_controller(parent)
    resume.run_controller(parent, auxiliary=True)
    auxiliary(parent, 'numeric-repeat', 'run_phase3_numeric_repeat.py')
    auxiliary(parent, 'modality-control', 'run_phase3_modality_control.py')
    auxiliary(parent, 'vgg-ln-transfer', 'run_phase3_vgg_ln.py')


if __name__ == '__main__':
    main(sys.argv[1])
