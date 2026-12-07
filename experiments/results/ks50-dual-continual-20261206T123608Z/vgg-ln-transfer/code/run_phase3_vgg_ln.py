"""Conditional fixed cross-task test of the successful KS50 closure candidate."""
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


def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(directory):
    parent=Path(directory).resolve();root=parent.parents[1];run=parent/'vgg-ln-transfer';run.mkdir(exist_ok=False)
    names=['plastic_modality_lr','ln4_p3_modality_lr']
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),
        'purpose':'Complete roadmap cross-task LN/modality-step validation using the fixed KS50 closure configuration; no VGG tuning.',
        'condition':'Original KS50 closure selection passes and three-seed mean gain vs LR4 is positive.',
        'observed_at_registration':'KS50 development and stress results, plus closure seed1 scores; other closure seeds and all new VGG scores not inspected.',
        'dataset':'vggsound','split':'holdout','videos':1236,'seed':1,'phase':'closure_confirm','variants':names,
        'references':'Reuse six single-corruption and clean rows from frozen vgg_confirm references on identical IDs; each condition resets the model.',
        'parent_protocol_sha256':digest(parent/'protocol.json'),
        'method_sha256':digest(root/'experiments/dasp_phase3.py'),
        'evaluator_sha256':digest(root/'experiments/evaluate_phase3.py'),
        'wrapper_sha256':digest(root/'experiments/evaluate_phase3_vgg_ln.py'),
        'script_sha256':digest(Path(__file__))}
    write(run/'protocol.json',protocol);(run/'code').mkdir()
    for name in ('evaluate_phase3_vgg_ln.py','run_phase3_vgg_ln.py'):
        shutil.copy2(root/'experiments'/name,run/'code'/name)
    status={'state':'waiting_for_prior_runs','jobs':[]};write(run/'status.json',status)
    try:
        while True:
            states=[read(base/'status.json')['state'] for base in
                    (parent,parent/'pair-audit',parent/'numeric-repeat',parent/'modality-control')]
            if states==['complete']*4:break
            if 'failed' in states:raise RuntimeError('Prior controller needs recovery')
            time.sleep(5)
        chosen=read(parent/'closure-selection.json')['selected']=='ln4_p3_modality_lr'
        gains=[]
        if chosen:
            for seed in (1,2,3):
                a=read(parent/f'ks50-closure_confirm-{seed}-ln4_p3_modality_lr.json')
                b=read(parent/f'ks50-closure_confirm-{seed}-plastic_lr4.json')
                gains.append(a['summary']['single_mean']-b['summary']['single_mean'])
        if not gains or sum(gains)/len(gains)<=0:
            write(run/'summary.json',{'complete':True,'skipped':True,'ks50_gains':gains,
                  'formal_jobs':0,'conditions':0,'scored_instances':0,'selection_unchanged':True})
            status.update(state='complete',skipped=True,seconds=0);write(run/'status.json',status)
            (run/'exit-code').write_text('0\n');return
        shutil.copy2(parent/'thresholds-vggsound.json',run/'thresholds-vggsound.json')
        start=time.perf_counter();status['state']='running';results={}
        for name in names:
            label='vggsound-closure_confirm-1-'+name
            argv=[sys.executable,'-u','experiments/evaluate_phase3_vgg_ln.py',str(run),name]
            job={'label':label,'state':'running','argv':argv};status['jobs'].append(job);write(run/'status.json',status)
            before=time.perf_counter()
            with (run/(label+'.log')).open('x') as log:
                p=subprocess.run(argv,cwd=root,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
            job.update(state='complete' if p.returncode==0 else 'failed',exit_code=p.returncode,seconds=time.perf_counter()-before)
            write(run/'status.json',status);assert p.returncode==0,label
            v=read(run/(label+'.json'));assert v['complete']
            assert v['method_sha256']==protocol['method_sha256'] and v['evaluator_sha256']==protocol['evaluator_sha256']
            results[label]=v
            print(json.dumps({'label':label,'summary':v['summary']}),flush=True)
        keys=set(next(iter(results.values()))['rows'])
        for name in ('source','baseline','plastic_lr4'):
            v=read(parent/f'vggsound-vgg_confirm-1-{name}.json')
            v['rows']={k:row for k,row in v['rows'].items() if k in keys}
            results['vggsound-closure_confirm-1-'+name]=v
        reference=results['vggsound-closure_confirm-1-plastic_lr4']
        for v in results.values():
            assert set(v['rows'])==keys
            for key,row in v['rows'].items():
                other=reference['rows'][key]
                assert row['ids']==other['ids'] and row['labels']==other['labels']
                assert row['correct']==sum(p==y for p,y in zip(row['predictions'],row['labels']))
                assert all(b['optimizer_steps']==b.get('expected_optimizer_steps',0) for b in row['batches'])
                if key=='clean':assert row['predictions']==other['predictions']
        from summarize_phase3 import paired
        comparisons={name:paired(results,'vggsound','closure_confirm','ln4_p3_modality_lr',name,'single')
                     for name in ('baseline','plastic_lr4','plastic_modality_lr')}
        summary={'complete':True,'skipped':False,'formal_jobs':2,'conditions':14,'scored_instances':17304,
            'ks50_gains':gains,'comparisons':comparisons,'selection_unchanged':True,
            'results':{k:{g:v['summary'][g] for g in ('single_mean','audio_mean','video_mean','clean')}
                       for k,v in results.items()}}
        assert digest(root/'experiments/evaluate_phase3_vgg_ln.py')==protocol['wrapper_sha256']
        write(run/'summary.json',summary)
        status.update(state='complete',seconds=time.perf_counter()-start,finished_utc=datetime.now(timezone.utc).isoformat())
        write(run/'status.json',status);(run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc());write(run/'status.json',status)
        (run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
