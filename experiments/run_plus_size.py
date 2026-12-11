"""Register size-calibration hypotheses, then serialize behind both existing queues."""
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
from evaluate_plus_size import MATCHED


def read(path):
    return json.loads(path.read_text())


def main(parent):
    data.setup()
    run = parent / 'vgg-size-threshold'
    run.mkdir(exist_ok=True)
    if (run / 'protocol.json').exists():
        protocol, status = read(run / 'protocol.json'), read(run / 'status.json')
        assert status['state'] != 'complete'
    else:
        main_status = read(parent / 'status.json')
        assert not any(j['label'].startswith('vggsound-p5_confirm') for j in main_status['jobs'])
        paths = [data.ROOT / 'experiments' / n for n in ('evaluate_plus_size.py', 'run_plus_size.py',
                 'P5_SIZE_THRESHOLD_SUPPLEMENT.md', 'diagnose_plus_thresholds.py')]
        protocol = {'registered_utc': datetime.now(timezone.utc).isoformat(), 'matched_controls': MATCHED,
                    'main_protocol_sha256': data.digest(parent / 'protocol.json'),
                    'input_sha256': {str(p): data.digest(p) for p in paths},
                    'diagnostic_sha256': data.digest(parent / 'threshold-batch-size-diagnostic.json'),
                    'development_informed': True, 'vgg_confirmation_started_at_registration': False,
                    'main_stage_at_registration': main_status['stage'],
                    'selection_rule': 'P5_SIZE_THRESHOLD_SUPPLEMENT.md', 'maximum_additional_jobs': 3}
        data.write_json(run / 'protocol.json', protocol)
        (run / 'code').mkdir(exist_ok=True)
        for path in paths:
            shutil.copy2(path, run / 'code' / path.name)
        shutil.copy2(parent / 'thresholds-vggsound.json', run)
        status = {'state': 'waiting_for_prior_runs', 'jobs': []}
        data.write_json(run / 'status.json', status)
    for path, digest in protocol['input_sha256'].items():
        assert data.digest(path) == digest

    def save():
        data.write_json(run / 'status.json', status)

    def evaluate(phase, name):
        label = f'vggsound-{phase}-1-{name}'
        output = run / (label + '.json')
        if output.exists():
            result = read(output)
            assert result['complete']
            return result
        job = {'label': label, 'state': 'running', 'argv': [sys.executable, '-u', 'experiments/evaluate_plus_size.py',
               str(run), '--phase', phase, '--variant', name]}
        status['jobs'].append(job)
        status['state'] = 'running'
        save()
        with (run / (label + '.log')).open('x') as log:
            process = subprocess.run(job['argv'], cwd=data.ROOT, env={**os.environ, 'OMP_NUM_THREADS': '4'},
                                     stdout=log, stderr=subprocess.STDOUT)
        job.update(state='complete' if process.returncode == 0 else 'failed', exit_code=process.returncode)
        save()
        assert process.returncode == 0, label
        result = read(output)
        assert result['complete']
        print(json.dumps({'label': label, 'summary': result['summary']}), flush=True)
        return result

    try:
        for earlier in (parent, parent / 'vgg-a4v1'):
            while True:
                previous = read(earlier / 'status.json')
                if previous['state'] == 'complete': break
                assert previous['state'] != 'failed', str(earlier)
                time.sleep(20)
        assert data.digest(parent / 'protocol.json') == protocol['main_protocol_sha256']
        for path, digest in read(parent / 'protocol.json')['input_sha256'].items():
            assert data.digest(path) == digest
        development = {n: evaluate('p5_dev', n) for n in MATCHED}
        decisions, eligible = {}, []
        for name, candidate in development.items():
            reference = read(parent / f'vggsound-p5_dev-1-{MATCHED[name]}.json')
            gains = {k: candidate['summary'][k + '_mean'] - reference['summary'][k + '_mean'] for k in ('dual', 'audio', 'video')}
            parity = candidate['rows']['clean']['predictions'] == reference['rows']['clean']['predictions']
            okay = gains['dual'] >= .002 and min(gains['audio'], gains['video']) >= -.002 and parity
            decisions[name] = {'eligible': okay, 'gains': gains, 'clean_parity': parity}
            if okay: eligible.append(name)
        selected = max(eligible, key=lambda n: development[n]['summary']['dual_mean']) if eligible else None
        selection = {'selected': selected, 'decisions': decisions}
        if (run / 'selection.json').exists(): assert read(run / 'selection.json') == selection
        else: data.write_json(run / 'selection.json', selection)
        if selected: evaluate('p5_confirm', selected)
        for path, digest in protocol['input_sha256'].items(): assert data.digest(path) == digest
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
