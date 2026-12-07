"""Conditionally evaluate a fixed matched-LR control, without altering selection."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def read(path):return json.loads(path.read_text())
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')
def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main(directory):
    parent=Path(directory).resolve();root=parent.parents[1];run=parent/'modality-control'
    run.mkdir(exist_ok=False)
    jobs=[('closure_dev',1),('closure_stress_forward',1),('closure_stress_reverse',1),
          *[('closure_confirm',seed) for seed in (1,2,3)]]
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),
        'purpose':'Isolate LN contribution from modality-specific external learning rates. Fixed before closure confirmation; execute only if ln4_p3_modality_lr passes the original gates.',
        'candidate':'ln4_p3_modality_lr','control':'plastic_modality_lr',
        'control_policy':{'plastic_lr':1,'plastic_lrs':{'a':1,'v':4}},'jobs':jobs,
        'parent_protocol_sha256':digest(parent/'protocol.json'),
        'method_sha256':digest(root/'experiments/dasp_phase3.py'),
        'evaluator_sha256':digest(root/'experiments/evaluate_phase3.py'),
        'wrapper_sha256':digest(root/'experiments/evaluate_phase3_modality_control.py'),
        'script_sha256':digest(Path(__file__))}
    write(run/'protocol.json',protocol)
    shutil.copy2(parent/'thresholds-ks50.json',run/'thresholds-ks50.json')
    (run/'code').mkdir()
    for name in ('run_phase3_modality_control.py','evaluate_phase3_modality_control.py'):
        shutil.copy2(root/'experiments'/name,run/'code'/name)
    status={'state':'waiting_for_prior_runs','jobs':[]};write(run/'status.json',status)
    try:
        while True:
            states=[read(base/'status.json')['state'] for base in (parent,parent/'pair-audit',parent/'numeric-repeat')]
            if states==['complete']*3:break
            if 'failed' in states:raise RuntimeError('Prior controller needs recovery')
            time.sleep(5)
        selection=read(parent/'closure-selection.json')
        if selection['selected']!='ln4_p3_modality_lr':
            write(run/'summary.json',{'complete':True,'skipped':True,'reason':'LN modality candidate did not pass the original gates',
                  'formal_jobs':0,'conditions':0,'scored_instances':0,'selection_unchanged':True})
            status.update(state='complete',skipped=True,seconds=0);write(run/'status.json',status)
            (run/'exit-code').write_text('0\n');return
        started=time.perf_counter();status['state']='running'
        results={}
        for phase,seed in jobs:
            label=f'ks50-{phase}-{seed}-plastic_modality_lr'
            argv=[sys.executable,'-u','experiments/evaluate_phase3_modality_control.py',str(run),'--phase',phase,'--seed',str(seed)]
            job={'label':label,'state':'running','argv':argv};status['jobs'].append(job);write(run/'status.json',status)
            before=time.perf_counter()
            with (run/(label+'.log')).open('x') as log:
                process=subprocess.run(argv,cwd=root,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
            job.update(state='complete' if process.returncode==0 else 'failed',exit_code=process.returncode,seconds=time.perf_counter()-before)
            write(run/'status.json',status);assert process.returncode==0,label
            value=read(run/(label+'.json'));assert value['complete'] and value['policy']==protocol['control_policy']
            assert value['method_sha256']==protocol['method_sha256'] and value['evaluator_sha256']==protocol['evaluator_sha256']
            results[label]=value
            candidate=read(parent/f'ks50-{phase}-{seed}-ln4_p3_modality_lr.json')
            results[f'ks50-{phase}-{seed}-ln4_p3_modality_lr']=candidate
            for key,row in value['rows'].items():
                other=candidate['rows'][key]
                assert row['ids']==other['ids'] and row['labels']==other['labels']
                assert row['correct']==sum(p==y for p,y in zip(row['predictions'],row['labels']))
                assert all(b['optimizer_steps']==b.get('expected_optimizer_steps',0) for b in row['batches'])
                if key=='clean':assert row['predictions']==other['predictions']
            print(json.dumps({'label':label,'summary':value['summary']}),flush=True)
        from summarize_phase3 import paired
        comparisons={phase:paired(results,'ks50',phase,'ln4_p3_modality_lr','plastic_modality_lr','single')
                     for phase in dict.fromkeys(phase for phase,_ in jobs)}
        controls={k:v for k,v in results.items() if k.endswith('-plastic_modality_lr')}
        summary={'complete':True,'skipped':False,'formal_jobs':len(controls),
            'conditions':sum(len(v['rows']) for v in controls.values()),
            'scored_instances':sum(r['n'] for v in controls.values() for r in v['rows'].values()),
            'comparisons':comparisons,'results':{k:v['summary'] for k,v in controls.items()},'selection_unchanged':True}
        assert digest(root/'experiments/evaluate_phase3_modality_control.py')==protocol['wrapper_sha256']
        write(run/'summary.json',summary)
        status.update(state='complete',seconds=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat())
        write(run/'status.json',status);(run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc());write(run/'status.json',status)
        (run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
