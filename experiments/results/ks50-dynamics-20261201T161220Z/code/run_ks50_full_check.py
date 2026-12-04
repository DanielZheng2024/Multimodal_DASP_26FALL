"""Queue descriptive full-set checks after fixed confirmation stages finish."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def read(p):return json.loads(p.read_text())


def main(run):
    run=Path(run).resolve()
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    cap=run/'feature-cap'
    status={'state':'queued','created_utc':datetime.now(timezone.utc).isoformat(),'jobs':[],
            'rule':'Full seed-1 check only for fixed candidates whose three confirmation seeds all improve over original. A feature-cap candidate must also improve over plastic_lr4 on average. This is descriptive, not a new independent test.'}
    def save():
        temp=run/'full-status.tmp';temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(run/'full-status.json')
    save()
    try:
        while True:
            states=[read(p/'status.json')['state'] for p in (run,cap)]
            if all(s=='complete' for s in states):break
            if 'failed' in states:raise RuntimeError('A prerequisite experiment failed')
            time.sleep(10)
        selected=[]
        for variant in read(run/'selection.json')['variants']:
            gains=[read(run/f'holdout-{s}-{variant}.json')['summary']['corrupt_mean']-
                   read(run/f'holdout-{s}-baseline.json')['summary']['corrupt_mean'] for s in (1,2,3)]
            if all(x>0 for x in gains):selected.append(('experiments/ks50_dynamics.py',run,variant))
        for variant in read(cap/'selection.json')['variants']:
            gains=[read(cap/f'holdout-{s}-{variant}.json')['summary']['corrupt_mean']-
                   read(run/f'holdout-{s}-baseline.json')['summary']['corrupt_mean'] for s in (1,2,3)]
            strong=[read(cap/f'holdout-{s}-{variant}.json')['summary']['corrupt_mean']-
                    read(run/f'holdout-{s}-plastic_lr4.json')['summary']['corrupt_mean'] for s in (1,2,3)]
            if all(x>0 for x in gains) and sum(strong)>0:selected.append(('experiments/ks50_feature_step.py',cap,variant))
        status['state']='running';save();started=time.perf_counter()
        jobs=[('experiments/ks50_dynamics.py',run,'baseline')]+selected if selected else []
        for script,directory,variant in jobs:
            argv=[sys.executable,'-u',script,'--phase','full','--seed','1','--variant',variant,'--run-dir',str(directory)]
            j={'variant':variant,'run_dir':str(directory),'argv':argv,'state':'running'};status['jobs'].append(j);save();t=time.perf_counter()
            with (directory/f'full-1-{variant}.log').open('w') as log:
                result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
            j.update(exit_code=result.returncode,seconds=time.perf_counter()-t,state='complete' if result.returncode==0 else 'failed');save()
            if result.returncode:raise RuntimeError(f'Full check failed: {variant}')
            payload=read(directory/f'full-1-{variant}.json')
            assert payload['complete'] and all(r['n']==2466 for r in payload['rows'].values())
            print('FULL_COMPLETE '+json.dumps({'variant':variant,**payload['summary']}),flush=True)
        status.update(state='complete',seconds=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat());save()
    except Exception:
        status.update(state='failed',error=traceback.format_exc());save();raise


if __name__=='__main__':main(sys.argv[1])
