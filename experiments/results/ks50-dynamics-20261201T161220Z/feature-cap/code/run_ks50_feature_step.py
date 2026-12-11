"""Queue the preregistered feature-step trial after the fixed-grid run."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import ks50_feature_step as trial


def main(run):
    evaluation=trial.dynamics.evaluation
    os.chdir(evaluation.ROOT)
    run=Path(run).resolve()
    parent=run.parent
    status={'state':'queued','jobs':[]}
    def save(): evaluation.write_json(run/'status.json',status)
    hashes={name:evaluation.digest(evaluation.ROOT/name) for name in (
        'experiments/ks50_feature_step.py','experiments/run_ks50_feature_step.py',
        'experiments/ks50_dynamics.py','experiments/ks50_adaptation.py','methods/dasp.py',
        'ckpt/cav-mae-ft-ks50.pth')}
    evaluation.write_json(run/'protocol.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'variants':trial.VARIANTS,'hashes':hashes,'preregistration':json.loads((run/'preregistered.json').read_text()),
        'splits':evaluation.original.video_split(),'role':'additional mechanism fixed before reading new holdout scores'})
    save()
    try:
        while True:
            state=json.loads((parent/'status.json').read_text())['state']
            if state=='complete':break
            if state=='failed':raise RuntimeError('Parent run failed')
            time.sleep(10)
        started=time.perf_counter()
        status.update(state='running',started_utc=datetime.now(timezone.utc).isoformat());save()
        def execute(phase,seed,variant):
            argv=[sys.executable,'-u','experiments/ks50_feature_step.py','--phase',phase,
                  '--seed',str(seed),'--variant',variant,'--run-dir',str(run)]
            job={'phase':phase,'seed':seed,'variant':variant,'argv':argv,'state':'running'}
            status['jobs'].append(job);save();t=time.perf_counter()
            with (run/f'{phase}-{seed}-{variant}.log').open('w') as log:
                r=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,
                                 env={**os.environ,'OMP_NUM_THREADS':'4'})
            job.update(exit_code=r.returncode,seconds=time.perf_counter()-t,state='complete' if r.returncode==0 else 'failed');save()
            if r.returncode:raise RuntimeError(f'Failed {phase}/{seed}/{variant}')
            d=json.loads((run/f'{phase}-{seed}-{variant}.json').read_text())
            print('JOB_COMPLETE '+json.dumps({'phase':phase,'seed':seed,'variant':variant,**d['summary']}),flush=True)
            return d
        development={}
        for name in trial.VARIANTS:
            development[name]=execute('dev',1,name)
            if name=='cap_off':
                reference=json.loads((parent/'dev-1-plastic_lr4.json').read_text())
                mismatches={}
                for k,r in reference['rows'].items():
                    other=development[name]['rows'][k]
                    assert r['ids']==other['ids'] and r['labels']==other['labels']
                    mismatches[k]=sum(a!=b for a,b in zip(r['predictions'],other['predictions']))
                evaluation.write_json(run/'control-parity.json',mismatches)
                assert not any(mismatches.values()),'Unclipped control changed predictions'
        base=json.loads((parent/'dev-1-baseline.json').read_text())['summary']
        strong=development['cap_off']['summary']
        eligible=[n for n in trial.VARIANTS if n!='cap_off' and development[n]['summary']['clean']>=base['clean']-.01]
        best=max(eligible,key=lambda n:development[n]['summary']['corrupt_mean']) if eligible else None
        selected=[]
        if best and development[best]['summary']['corrupt_mean']>=max(base['corrupt_mean']+.002,strong['corrupt_mean']+.001):selected=[best]
        selection={'variants':selected,'script_sha256':hashes['experiments/ks50_adaptation.py'],
            'intervention_sha256':hashes['experiments/ks50_feature_step.py'],
            'parent_intervention_sha256':hashes['experiments/ks50_dynamics.py'],
            'splits':evaluation.original.video_split(),'frozen_utc':datetime.now(timezone.utc).isoformat(),
            'development_summaries':{k:v['summary'] for k,v in development.items()}}
        evaluation.write_json(run/'selection.json',selection)
        print('SELECTION '+json.dumps(selected),flush=True)
        for seed in (1,2,3):
            for name in selected:
                result=execute('holdout',seed,name)
                for control in ('baseline','plastic_lr4'):
                    reference=json.loads((parent/f'holdout-{seed}-{control}.json').read_text())
                    for k,r in reference['rows'].items():
                        assert r['ids']==result['rows'][k]['ids'] and r['labels']==result['rows'][k]['labels']
        assert all(evaluation.digest(evaluation.ROOT/p)==h for p,h in hashes.items())
        status.update(state='complete',seconds=time.perf_counter()-started,selected=selected,
                      hashes_reverified=True,finished_utc=datetime.now(timezone.utc).isoformat());save()
        (run/'exit-code').write_text('0\n')
        print('EXPERIMENT_COMPLETE',flush=True)
    except Exception:
        status.update(state='failed',error=traceback.format_exc());save()
        (run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
