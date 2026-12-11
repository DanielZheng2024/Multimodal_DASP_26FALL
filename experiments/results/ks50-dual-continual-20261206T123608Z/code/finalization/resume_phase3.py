"""Resume frozen phase-3 orchestration after server shutdown, preserving evidence.

Only initialization and job dispatch are replaced. All selection, evaluation,
summary, and final verification code is copied verbatim from frozen controllers.
Generated controllers and their exact diffs are archived before execution.
"""
from datetime import datetime, timezone
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import phase3_data as data


def read(path):
    return json.loads(path.read_text())


def verify(parent):
    protocol = read(parent / 'protocol.json')
    for path, expected in protocol['hashes'].items():
        assert data.digest(data.ROOT / path) == expected, path
    for path, expected in protocol['auxiliary_hashes'].items():
        assert data.digest(path) == expected, path
    assert data.digest(parent / 'thresholds-ks50.json') == protocol['threshold_sha256']
    assert read(parent / 'smoke.json')['complete']
    extra = read(parent / 'pair-audit/protocol.json')
    assert extra['parent_protocol_sha256'] == data.digest(parent / 'protocol.json')
    assert extra['script_sha256'] == data.digest(data.ROOT / 'experiments/run_dual_pair_audit.py')
    return protocol


def prepare(run):
    status = read(run / 'status.json')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    archive = run / 'recovery' / stamp
    archive.mkdir(parents=True, exist_ok=False)
    for name in ('status.json', 'exit-code', 'controller.log'):
        if (run / name).exists():
            shutil.copy2(run / name, archive / name)
    prior = []
    interrupted = []
    for job in status['jobs']:
        if job['state'] in ('complete', 'failed'):
            prior.append(job)
            if job['state'] == 'complete' and job['label'].startswith(('ks50-', 'vggsound-')):
                result = read(run / (job['label'] + '.json'))
                assert result['complete'], job['label']
            continue
        assert job['state'] == 'running', job
        interrupted.append(job)
        for suffix in ('.json', '.partial.json', '.log'):
            path = run / (job['label'] + suffix)
            if path.exists():
                # The whole interrupted job is repeated from its original reset.
                path.rename(archive / path.name)
    stable = {p.name: data.digest(p) for p in run.glob('*.json')
              if p.name != 'status.json' and not p.name.endswith('.partial.json')}
    note = {'created_utc': datetime.now(timezone.utc).isoformat(),
            'reason': 'Server powered off during continual_reverse baseline; resumed on user request.',
            'interrupted_jobs': interrupted, 'preserved_sha256': stable,
            'resumer_sha256': data.digest(__file__),
            'prior_completed_job_seconds': sum(j.get('seconds', 0) for j in prior),
            'policy': 'Reuse completed outputs; restart interrupted whole jobs; unchanged frozen selection and evaluator.'}
    data.write_json(archive / 'recovery.json', note)
    shutil.copy2(__file__, archive / Path(__file__).name)
    status['jobs'] = prior
    status.pop('error', None)
    status['state'] = 'running'
    status['recovery_directory'] = str(archive.relative_to(run))
    return status, archive, stable


def dispatch(run, status, script, args, label, critical=True):
    argv = [sys.executable, '-u', 'experiments/' + script, *args]
    previous = [j for j in status['jobs'] if j['label'] == label]
    if previous:
        assert len(previous) == 1 and previous[0]['argv'] == argv, label
        assert previous[0]['state'] in ('complete', 'failed'), label
        print('REUSED ' + label, flush=True)
        return previous[0]['state'] == 'complete'
    job = {'label': label, 'state': 'running', 'argv': argv}
    status['jobs'].append(job)
    data.write_json(run / 'status.json', status)
    before = time.perf_counter()
    with (run / (label + '.log')).open('x') as log:
        process = subprocess.run(argv, cwd=data.ROOT, stdout=log,
                                 stderr=subprocess.STDOUT, env={**os.environ, 'OMP_NUM_THREADS': '4'})
    job.update(state='complete' if process.returncode == 0 else 'failed',
               exit_code=process.returncode, seconds=time.perf_counter() - before)
    data.write_json(run / 'status.json', status)
    if process.returncode and critical:
        raise RuntimeError('Required job failed: ' + label)
    return process.returncode == 0


def run_controller(parent, auxiliary=False):
    protocol = verify(parent)
    run = parent / 'pair-audit' if auxiliary else parent
    if read(run / 'status.json')['state'] == 'complete':
        return
    status, archive, stable = prepare(run)
    name = 'run_dual_pair_audit.py' if auxiliary else 'run_phase3.py'
    source = (run / 'code' / name).read_text()
    assert source == (data.ROOT / 'experiments' / name).read_text()
    start = source.index('    data.setup();')
    if auxiliary:
        stop = source.index('    try:\n', start)
        prefix = """    data.setup();parent=Path(directory).resolve();run=parent/'pair-audit'
    protocol=read(run/'protocol.json');names=protocol['variants'];status=RESUME_STATUS
"""
        transformed = source[:start] + prefix + source[stop:]
        start = transformed.index("            job={'label':label")
        stop = transformed.index("            value=read(run/(label+'.json'))", start)
        replacement = """            dispatch(run,status,'evaluate_phase3.py',args[3:],label)
"""
        transformed = transformed[:start] + replacement + transformed[stop:]
    else:
        stop = source.index('    def evaluate(', start)
        prefix = """    data.setup();run=Path(directory).resolve();protocol=read(run/'protocol.json')
    hashes=protocol['hashes'];auxiliary=protocol['auxiliary_hashes'];status=RESUME_STATUS
    started=time.perf_counter()
    def save():data.write_json(run/'status.json',status)
    def execute(script,args,label,critical=True):
        return dispatch(run,status,script,args,label,critical)
"""
        transformed = source[:start] + prefix + source[stop:]
    (archive / name).write_text(transformed)
    (archive / 'controller.diff').write_text(''.join(difflib.unified_diff(
        source.splitlines(True), transformed.splitlines(True), fromfile='frozen/' + name, tofile='resumed/' + name)))
    original_write = data.write_json

    def preserve(path, value):
        path = Path(path)
        if path.parent == run and path.name in stable:
            previous = read(path)
            a = {k: v for k, v in previous.items() if k != 'frozen_utc'}
            b = {k: v for k, v in value.items() if k != 'frozen_utc'}
            assert a == b, 'Frozen result/decision changed: ' + str(path)
            return
        original_write(path, value)

    data.write_json = preserve
    namespace = {'__name__': 'phase3_recovery', '__file__': str(data.ROOT / 'experiments' / name),
                 'RESUME_STATUS': status, 'dispatch': dispatch}
    try:
        exec(compile(transformed, str(archive / name), 'exec'), namespace)
        namespace['main'](str(parent))
        assert all(data.digest(run / p) == sha for p, sha in stable.items())
        original_write(archive / 'verification.json', {'complete': True, 'preserved_files': len(stable),
                       'finished_utc': datetime.now(timezone.utc).isoformat()})
    finally:
        data.write_json = original_write


if __name__ == '__main__':
    parent = Path(sys.argv[1]).resolve()
    run_controller(parent)
    run_controller(parent, auxiliary=True)
