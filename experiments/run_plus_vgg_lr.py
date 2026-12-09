"""Preregister one VGG LR hypothesis and wait for exclusive GPU availability."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import phase3_data as data

NAMES = ['fallback_a4v1', 'plus_a4v1']


def read(path):
    return json.loads(path.read_text())


def main(parent):
    data.setup()
    run = parent / 'vgg-a4v1'
    run.mkdir(exist_ok=True)
    protocol_path = run / 'protocol.json'
    if protocol_path.exists():
        protocol = read(protocol_path)
        status = read(run / 'status.json')
        assert status['state'] != 'complete'
    else:
        # Registration must precede VGG confirmation; the KS50 source confirmation may already run.
        main_status = read(parent / 'status.json')
        assert not any(j['label'].startswith('vggsound-p5_confirm') for j in main_status['jobs'])
        paths = [data.ROOT / 'experiments' / n for n in ('evaluate_plus_vgg_lr.py', 'run_plus_vgg_lr.py', 'P5_VGG_LR_SUPPLEMENT.md')]
        protocol = {'registered_utc': datetime.now(timezone.utc).isoformat(),
                    'main_protocol_sha256': data.digest(parent / 'protocol.json'),
                    'input_sha256': {str(p): data.digest(p) for p in paths},
                    'variants': NAMES, 'plastic_lrs': {'a': .0004, 'v': .0001},
                    'development_informed': True, 'main_jobs_completed_at_registration': sum(j['state']=='complete' for j in main_status['jobs']),
                    'main_stage_at_registration': main_status['stage'],
                    'vgg_confirmation_started_at_registration': False,
                    'selection_rule': 'P5_VGG_LR_SUPPLEMENT.md', 'confirmation_scores_used_for_selection': False}
        data.write_json(protocol_path, protocol)
        (run / 'code').mkdir(exist_ok=True)
        for path in paths:
            shutil.copy2(path, run / 'code' / path.name)
        shutil.copy2(parent / 'thresholds-vggsound.json', run)
        status = {'state': 'waiting_for_main', 'jobs': []}
        data.write_json(run / 'status.json', status)
    for p, digest in protocol['input_sha256'].items():
        assert data.digest(p) == digest, p
    assert data.digest(parent / 'protocol.json') == protocol['main_protocol_sha256']

    def save():
        data.write_json(run / 'status.json', status)

    def evaluate(phase, name):
        label = f'vggsound-{phase}-1-{name}'
        output = run / (label + '.json')
        if output.exists():
            result = read(output)
            assert result['complete']
            return result
        argv = [sys.executable, '-u', 'experiments/evaluate_plus_vgg_lr.py', str(run), '--phase', phase, '--variant', name]
        job = {'label': label, 'state': 'running', 'argv': argv}
        status['jobs'].append(job)
        status['state'] = 'running'
        save()
        with (run / (label + '.log')).open('x') as log:
            process = subprocess.run(argv, cwd=data.ROOT, env={**os.environ, 'OMP_NUM_THREADS': '4'}, stdout=log, stderr=subprocess.STDOUT)
        job.update(state='complete' if process.returncode == 0 else 'failed', exit_code=process.returncode)
        save()
        assert process.returncode == 0, label
        result = read(output)
        assert result['complete']
        print(json.dumps({'label': label, 'summary': result['summary']}), flush=True)
        return result

    try:
        while True:
            main_status = read(parent / 'status.json')
            if main_status['state'] == 'complete':
                break
            assert main_status['state'] != 'failed', 'Main matrix failed; do not start another GPU process.'
            time.sleep(20)
        for path, digest in read(parent / 'protocol.json')['input_sha256'].items():
            assert data.digest(path) == digest, path
        development = {name: evaluate('p5_dev', name) for name in NAMES}
        candidate = development['plus_a4v1']
        reference = read(parent / 'vggsound-p5_dev-1-dual_lr4.json')
        control = development['fallback_a4v1']
        gains = {k: candidate['summary'][k + '_mean'] - reference['summary'][k + '_mean'] for k in ('dual', 'audio', 'video')}
        gains['single_vs_matched'] = candidate['summary']['single_mean'] - control['summary']['single_mean']
        parity = candidate['rows']['clean']['predictions'] == reference['rows']['clean']['predictions']
        selected = gains['dual'] >= .002 and min(gains['audio'], gains['video'], gains['single_vs_matched']) >= -.002 and parity
        decision = {'selected': selected, 'gains': gains, 'clean_parity': parity}
        if (run / 'selection.json').exists():
            assert read(run / 'selection.json') == decision
        else:
            data.write_json(run / 'selection.json', decision)
        if selected:
            for name in NAMES:
                evaluate('p5_confirm', name)
        for path, digest in protocol['input_sha256'].items():
            assert data.digest(path) == digest, path
        status.update(state='complete', completed_utc=datetime.now(timezone.utc).isoformat(), selected=selected)
        save()
        (run / 'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed', error=traceback.format_exc())
        save()
        (run / 'exit-code').write_text('1\n')
        raise


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
