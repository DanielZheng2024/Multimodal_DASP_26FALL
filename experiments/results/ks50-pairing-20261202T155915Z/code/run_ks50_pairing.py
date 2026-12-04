"""Freeze method candidates, select on development, and test reserved conditions."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import ks50_pairing as trial


def read(path):return json.loads(path.read_text())


def main(directory):
    os.chdir(trial.ROOT)
    run=Path(directory).resolve();run.mkdir(exist_ok=True)
    assert not (run/'protocol.json').exists()
    evaluation=trial.evaluation
    files=['experiments/ks50_mechanisms.py','experiments/ks50_pairing.py','experiments/run_ks50_pairing.py',
           'experiments/ks50_dynamics.py','experiments/ks50_adaptation.py','experiments/ks50_single.py',
           'methods/dasp.py','models/cav_mae.py','cfgs/ks50_c/dasp.yaml','datasets/ks50_list/test_list.json',
           'ckpt/cav-mae-ft-ks50.pth']
    hashes={name:evaluation.digest(trial.ROOT/name) for name in files}
    protocol={'round':'paired_followup','created_utc':datetime.now(timezone.utc).isoformat(),'variants':trial.VARIANTS,'hashes':hashes,
        'splits':evaluation.original.video_split(),'development_seed':1,'confirmation_seeds':[1,2,3],
        'original_conditions':evaluation.original.CONDITIONS,'reserved_conditions':trial.NOVEL_CONDITIONS,
        'selection_rule':'At most two distinct method families, ranked by gain over matched learning-rate control; development >=0.2pp over original, >=0.1pp over matched-LR control, clean drop <=0.5pp. Cross-context must also beat same-capacity self-context by >=0.1pp. Choose best within each family by matched-control gain. References are original and plastic_lr4. Existing video holdout reused; reserved corruption types never used for selection.',
        'full_rule':'Full seed1 check only if a selected method improves over original in all three original-condition holdout seeds, and has positive mean gain over plastic_lr4 on both original and reserved conditions.',
        'batch_size':64,'workers':4,'severity':5,'setting':'reset_each_shift','mixed_precision':True,
        'label_usage':'Scoring and development selection only; adaptation receives audio and video tensors only'}
    evaluation.write_json(run/'protocol.json',protocol)
    status={'state':'running','jobs':[],'started_utc':datetime.now(timezone.utc).isoformat()}
    started=time.perf_counter()
    def save():evaluation.write_json(run/'status.json',status)
    save()
    def execute(phase,seed,variant,suite='original'):
        target=run if suite=='original' else run/'novel'
        argv=[sys.executable,'-u','experiments/ks50_pairing.py','--phase',phase,'--seed',str(seed),
              '--variant',variant,'--suite',suite,'--run-dir',str(target)]
        job={'phase':phase,'seed':seed,'variant':variant,'suite':suite,'argv':argv,'state':'running'}
        status['jobs'].append(job);save();before=time.perf_counter()
        with (target/f'{phase}-{seed}-{variant}.log').open('w') as log:
            p=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
        job.update(state='complete' if p.returncode==0 else 'failed',exit_code=p.returncode,seconds=time.perf_counter()-before);save()
        assert p.returncode==0,f'Failed {suite}/{phase}/{seed}/{variant}'
        result=read(target/f'{phase}-{seed}-{variant}.json');assert result['complete']
        print('JOB_COMPLETE '+json.dumps({'phase':phase,'suite':suite,'seed':seed,'variant':variant,**result['summary']}),flush=True)
        return result
    try:
        development={}
        for name in trial.VARIANTS:
            development[name]=execute('dev',1,name)
            if name=='control':
                mismatches={}
                for k,row in development['baseline']['rows'].items():
                    other=development[name]['rows'][k]
                    assert row['ids']==other['ids'] and row['labels']==other['labels']
                    mismatches[k]=sum(a!=b for a,b in zip(row['predictions'],other['predictions']))
                evaluation.write_json(run/'control-parity.json',mismatches)
                assert not any(mismatches.values()),'Rewritten control changed baseline predictions'
        decisions={};eligible=[]
        original=development['baseline']['summary']
        for name,policy in trial.VARIANTS.items():
            if policy['family'] in ('reference','capacity_control'):continue
            reference='plastic_lr4' if policy['plastic_lr_mult']==4 else 'baseline'
            s=development[name]['summary']
            gain=s['corrupt_mean']-development[reference]['summary']['corrupt_mean']
            valid=(s['corrupt_mean']>=original['corrupt_mean']+.002 and gain>=.001 and s['clean']>=original['clean']-.005)
            capacity_gain=None
            if name=='context_cross_lr4':
                capacity_gain=s['corrupt_mean']-development['context_self_lr4']['summary']['corrupt_mean']
                valid=valid and capacity_gain>=.001
            decisions[name]={'eligible':valid,'family':policy['family'],'reference':reference,'gain_over_reference':gain,'capacity_gain':capacity_gain}
            if valid:eligible.append(name)
        best=[]
        for family in ('context','paired'):
            names=[n for n in eligible if trial.VARIANTS[n]['family']==family]
            if names:best.append(max(names,key=lambda n:decisions[n]['gain_over_reference']))
        selected=sorted(best,key=lambda n:decisions[n]['gain_over_reference'],reverse=True)[:2]
        controls=['baseline','plastic_lr4']
        if 'context_cross_lr4' in selected and 'context_self_lr4' not in selected:controls.append('context_self_lr4')
        selection={'frozen_utc':datetime.now(timezone.utc).isoformat(),'variants':selected,'controls':controls,
            'method_sha256':hashes['experiments/ks50_mechanisms.py'],'intervention_sha256':hashes['experiments/ks50_pairing.py'],'splits':protocol['splits'],
            'decisions':decisions,'development_summaries':{n:d['summary'] for n,d in development.items()}}
        evaluation.write_json(run/'selection.json',selection)
        print('SELECTION '+json.dumps(selected),flush=True)
        if selected:
            for seed in (1,2,3):
                for name in controls+selected:execute('holdout',seed,name)
            data=run/'novel-data'
            while True:
                ds=read(data/'data-status.json')
                if ds['state']=='complete':break
                assert ds['state']!='failed',ds
                time.sleep(10)
            assert evaluation.digest(data/'data-manifest.json')==ds['manifest_sha256']
            protocol['reserved_data_manifest_sha256']=ds['manifest_sha256']
            evaluation.write_json(run/'data-binding.json',{'manifest_sha256':ds['manifest_sha256'],'bound_utc':datetime.now(timezone.utc).isoformat()})
            novel=run/'novel';novel.mkdir(exist_ok=True)
            evaluation.write_json(novel/'selection.json',selection)
            for seed in (1,2,3):
                for name in controls+selected:execute('holdout',seed,name,'novel')
            full_selected=[]
            for name in selected:
                gains=[];strong=[];reserved=[]
                for seed in (1,2,3):
                    score=read(run/f'holdout-{seed}-{name}.json')['summary']['corrupt_mean']
                    gains.append(score-read(run/f'holdout-{seed}-baseline.json')['summary']['corrupt_mean'])
                    strong.append(score-read(run/f'holdout-{seed}-plastic_lr4.json')['summary']['corrupt_mean'])
                    reserved.append(read(novel/f'holdout-{seed}-{name}.json')['summary']['corrupt_mean']-read(novel/f'holdout-{seed}-plastic_lr4.json')['summary']['corrupt_mean'])
                if all(x>0 for x in gains) and sum(strong)>0 and sum(reserved)>0:full_selected.append(name)
            evaluation.write_json(run/'full-selection.json',{'variants':full_selected,'rule':protocol['full_rule']})
            if full_selected:
                for name in controls+full_selected:execute('full',1,name)
        assert all(evaluation.digest(trial.ROOT/name)==sha for name,sha in hashes.items())
        status.update(state='complete',seconds=time.perf_counter()-started,selected=selected,hashes_reverified=True,
                      finished_utc=datetime.now(timezone.utc).isoformat());save()
        (run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc());save();(run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
