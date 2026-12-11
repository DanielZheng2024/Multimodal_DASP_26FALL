"""Run the preregistered stronger control only when method confirmation warrants it."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import ks50_mechanisms as base


def read(p):return json.loads(p.read_text())


def main(directory):
    os.chdir(base.ROOT);parent=Path(directory).resolve();run=parent/'step-control';run.mkdir(exist_ok=True)
    status={'state':'queued','jobs':[],'created_utc':datetime.now(timezone.utc).isoformat()}
    def save():base.evaluation.write_json(run/'status.json',status)
    save()
    try:
        while True:
            state=read(parent/'status.json')['state']
            if state=='complete':break
            if state in ('failed','paused'):raise RuntimeError(f'Parent {state}')
            time.sleep(10)
        selection=read(parent/'selection.json');candidate='context_self_lr4'
        passed=candidate in selection['variants']
        for suite,target in [('original',parent),('novel',parent/'novel')]:
            if not passed:break
            gains=[];against_original=[]
            for seed in (1,2,3):
                score=read(target/f'holdout-{seed}-{candidate}.json')['summary']['corrupt_mean']
                gains.append(score-read(target/f'holdout-{seed}-plastic_lr4.json')['summary']['corrupt_mean'])
                against_original.append(score-read(target/f'holdout-{seed}-baseline.json')['summary']['corrupt_mean'])
            passed=passed and sum(gains)>0 and (suite!='original' or all(x>0 for x in against_original))
        if not passed:
            status.update(state='complete',skipped=True,reason='Method did not meet preregistered confirmation rule',seconds=0);save();return
        hashes={name:base.evaluation.digest(base.ROOT/name) for name in ['experiments/ks50_step_control.py','experiments/run_ks50_step_control.py']}
        base.evaluation.write_json(run/'protocol.json',{'registered':read(parent/'step-control-preregistered.json'),'hashes':hashes})
        selection={**selection,'variants':['step_matched'],'controls':[]}
        started=time.perf_counter();status['state']='running';save()
        for suite in ['original','novel']:
            target=run/suite;target.mkdir(exist_ok=True);base.evaluation.write_json(target/'selection.json',selection)
            for seed in (1,2,3):
                argv=[sys.executable,'-u','experiments/ks50_step_control.py','--seed',str(seed),'--suite',suite,'--run-dir',str(target)]
                job={'suite':suite,'seed':seed,'variant':'step_matched','argv':argv,'state':'running'}
                status['jobs'].append(job);save();before=time.perf_counter()
                with (target/f'holdout-{seed}-step_matched.log').open('w') as log:
                    result=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
                job.update(state='complete' if result.returncode==0 else 'failed',exit_code=result.returncode,seconds=time.perf_counter()-before);save()
                assert result.returncode==0
        assert all(base.evaluation.digest(base.ROOT/n)==h for n,h in hashes.items())
        status.update(state='complete',seconds=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat());save()
    except Exception:
        status.update(state='failed',error=traceback.format_exc());save();raise


if __name__=='__main__':main(sys.argv[1])
