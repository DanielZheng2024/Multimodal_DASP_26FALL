"""Bounded, preregistered test of directional protection inside shared fusion."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import ks50_directed_fusion as trial


def read(path):return json.loads(path.read_text())


def main(directory,reference_directory):
    os.chdir(trial.ROOT)
    run=Path(directory).resolve();reference=Path(reference_directory).resolve()
    evaluation=trial.evaluation
    assert read(reference/'status.json')['state']=='complete'
    assert read(reference/'step-control/status.json')['state']=='complete'
    assert not (run/'protocol.json').exists()
    files=['experiments/ks50_directed_fusion.py','experiments/run_ks50_directed_fusion.py',
        'experiments/smoke_ks50_directed_fusion.py','experiments/ks50_mechanisms.py',
        'experiments/ks50_dynamics.py','experiments/ks50_adaptation.py','experiments/ks50_single.py',
        'methods/dasp.py','models/cav_mae.py','cfgs/ks50_c/dasp.yaml',
        'datasets/ks50_list/test_list.json','ckpt/cav-mae-ft-ks50.pth']
    hashes={name:evaluation.digest(trial.ROOT/name) for name in files}
    old=read(reference/'protocol.json')
    for name,sha in old['hashes'].items():
        if name in hashes:assert hashes[name]==sha,name
    prereg=read(run/'preregistered.json')
    protocol={**prereg,'round':'directed_fusion','created_utc':datetime.now(timezone.utc).isoformat(),
        'variants':trial.VARIANTS,'hashes':hashes,'splits':evaluation.original.video_split(),
        'original_conditions':evaluation.original.CONDITIONS,'reserved_conditions':trial.NOVEL_CONDITIONS,
        'reference_directory':str(reference),'batch_size':64,'workers':4,'severity':5,
        'setting':'reset_each_shift','mixed_precision':True,
        'label_usage':'Scoring and development selection only; adaptation receives audio/video tensors only'}
    assert protocol['splits']==old['splits']
    evaluation.write_json(run/'protocol.json',protocol)
    status={'state':'running','jobs':[],'started_utc':datetime.now(timezone.utc).isoformat()}
    started=time.perf_counter()
    def save():evaluation.write_json(run/'status.json',status)
    save()
    def execute(phase,seed,name,suite='original'):
        target=run if suite=='original' else run/'novel'
        argv=[sys.executable,'-u','experiments/ks50_directed_fusion.py','--phase',phase,'--seed',str(seed),
              '--variant',name,'--suite',suite,'--run-dir',str(target)]
        job={'phase':phase,'seed':seed,'variant':name,'suite':suite,'state':'running','argv':argv}
        status['jobs'].append(job);save();before=time.perf_counter()
        with (target/f'{phase}-{seed}-{name}.log').open('w') as log:
            p=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
        job.update(state='complete' if p.returncode==0 else 'failed',exit_code=p.returncode,seconds=time.perf_counter()-before);save()
        assert p.returncode==0,f'{suite}/{phase}/{seed}/{name} failed'
        result=read(target/f'{phase}-{seed}-{name}.json');assert result['complete']
        print('JOB_COMPLETE '+json.dumps({'phase':phase,'suite':suite,'seed':seed,'variant':name,**result['summary']}),flush=True)
        return result
    try:
        dev={}
        for name in trial.VARIANTS:
            dev[name]=execute('dev',1,name)
            if name=='control':
                mismatch={}
                for key,row in dev['baseline']['rows'].items():
                    other=dev[name]['rows'][key]
                    assert row['ids']==other['ids'] and row['labels']==other['labels']
                    mismatch[key]=sum(p!=q for p,q in zip(row['predictions'],other['predictions']))
                evaluation.write_json(run/'control-parity.json',mismatch)
                assert not any(mismatch.values())
        reference_check={}
        for name in ['baseline','plastic_lr4']:
            previous=read(reference/f'dev-1-{name}.json');reference_check[name]={}
            for key,row in dev[name]['rows'].items():
                other=previous['rows'][key]
                assert row['ids']==other['ids'] and row['labels']==other['labels']
                reference_check[name][key]=sum(p!=q for p,q in zip(row['predictions'],other['predictions']))
        evaluation.write_json(run/'reference-dev-parity.json',reference_check)
        # Identical source code/protocol and recorded numerical variation are required for reuse.
        reuse=not any(reference_check['baseline'].values()) and sum(reference_check['plastic_lr4'].values())<=1
        decisions={};eligible=[]
        original=dev['baseline']['summary'];strong=dev['plastic_lr4']['summary']
        for name in trial.CANDIDATES:
            score=dev[name]['summary']
            gain=score['corrupt_mean']-strong['corrupt_mean']
            valid=gain>=.003 and score['corrupt_mean']>=original['corrupt_mean']+.002 and score['clean']>=original['clean']-.005
            decisions[name]={'eligible':valid,'gain_over_lr4':gain,'gain_over_original':score['corrupt_mean']-original['corrupt_mean']}
            if valid:eligible.append(name)
        selected=sorted(eligible,key=lambda n:dev[n]['summary']['corrupt_mean'],reverse=True)[:1]
        selection={'frozen_utc':datetime.now(timezone.utc).isoformat(),'variants':selected,
            'controls':['baseline','plastic_lr4','source_plain','source_directed','bidirectional_lr4'],
            'splits':protocol['splits'],'method_sha256':hashes['experiments/ks50_mechanisms.py'],
            'intervention_sha256':hashes['experiments/ks50_directed_fusion.py'],
            'decisions':decisions,'reuse_references':reuse,'development_summaries':{n:p['summary'] for n,p in dev.items()}}
        evaluation.write_json(run/'selection.json',selection)
        print('SELECTION '+json.dumps(selected),flush=True)
        if selected:
            (run/'novel').mkdir(exist_ok=True)
            evaluation.write_json(run/'novel/selection.json',selection)
            provenance=[]
            for suite,old_target,target in [('original',reference,run),('novel',reference/'novel',run/'novel')]:
                for seed in (1,2,3):
                    for name in ['baseline','plastic_lr4']:
                        if reuse:
                            source=old_target/f'holdout-{seed}-{name}.json';destination=run/'references'/suite/source.name
                            destination.parent.mkdir(parents=True,exist_ok=True);payload=read(source)
                            assert payload['complete'] and payload['method_sha256']==hashes['experiments/ks50_mechanisms.py']
                            shutil.copyfile(source,destination)
                            provenance.append({'source':str(source),'destination':str(destination.relative_to(run)),'sha256':evaluation.digest(source)})
                        else:execute('holdout',seed,name,suite)
                    execute('holdout',seed,selected[0],suite)
                # Separate diagnostic ablations, a single seed, never used for reselection.
                for name in ['source_plain','source_directed','bidirectional_lr4']:execute('holdout',1,name,suite)
            evaluation.write_json(run/'reference-provenance.json',{'reused':reuse,'files':provenance,
                'source_protocol_sha256':evaluation.digest(reference/'protocol.json'),
                'note':'Cached algorithmically identical references; not newly run independent measurements. Development numerical discrepancies are recorded.'})
        assert all(evaluation.digest(trial.ROOT/name)==sha for name,sha in hashes.items())
        status.update(state='complete',seconds=time.perf_counter()-started,selected=selected,hashes_reverified=True,
                      finished_utc=datetime.now(timezone.utc).isoformat());save();(run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc());save();(run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
