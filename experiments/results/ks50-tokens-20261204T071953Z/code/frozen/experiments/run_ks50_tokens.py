"""Frozen development selection, long-stream diagnostics and reserved confirmation."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import ks50_tokens as trial


def read(path):return json.loads(path.read_text())


def main(directory):
    os.chdir(trial.ROOT);run=Path(directory).resolve();e=trial.evaluation
    assert read(run/'smoke.json')['complete']
    assert read(run/'smoke.json')['method_sha256']==e.digest(trial.__file__)
    assert not (run/'protocol.json').exists()
    paths=['experiments/ks50_tokens.py','experiments/run_ks50_tokens.py','experiments/smoke_ks50_tokens.py',
        'experiments/prepare_ks50_token_reserved.py','experiments/ks50_mechanisms.py','experiments/ks50_dynamics.py',
        'experiments/ks50_adaptation.py','experiments/ks50_single.py','methods/dasp.py','models/cav_mae.py',
        'cfgs/ks50_c/dasp.yaml','datasets/ks50_list/test_list.json','ckpt/cav-mae-ft-ks50.pth']
    hashes={p:e.digest(trial.ROOT/p) for p in paths}
    protocol={**read(run/'preregistered.json'),'round':'token_reliability','frozen_utc':datetime.now(timezone.utc).isoformat(),
        'variants':trial.VARIANTS,'candidates':trial.CANDIDATES,'suites':trial.SUITES,
        'splits':e.original.video_split(),'hashes':hashes,'batch_size':64,'workers':4,'confirmation_seeds':[1,2,3]}
    e.write_json(run/'protocol.json',protocol)
    for p in paths:
        if p.endswith('.pth'):continue
        target=run/'code/frozen'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(trial.ROOT/p,target)
    state={'state':'running','jobs':[],'started_utc':datetime.now(timezone.utc).isoformat()};started=time.perf_counter()
    def save():e.write_json(run/'status.json',state)
    save()
    def execute(phase,seed,variant,suite='original'):
        target=run if suite=='original' else run/'reserved';target.mkdir(exist_ok=True)
        argv=[sys.executable,'-u','experiments/ks50_tokens.py','--phase',phase,'--seed',str(seed),
              '--variant',variant,'--suite',suite,'--run-dir',str(target)]
        job={'phase':phase,'seed':seed,'variant':variant,'suite':suite,'state':'running','argv':argv}
        state['jobs'].append(job);save();before=time.perf_counter()
        with (target/f'{phase}-{seed}-{variant}.log').open('w') as log:
            p=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
        job.update(state='complete' if p.returncode==0 else 'failed',exit_code=p.returncode,seconds=time.perf_counter()-before);save()
        assert p.returncode==0,f'{phase}/{seed}/{variant}/{suite} failed'
        result=read(target/f'{phase}-{seed}-{variant}.json');assert result['complete']
        print('JOB_COMPLETE '+json.dumps({'phase':phase,'seed':seed,'variant':variant,'suite':suite,**result['summary']}),flush=True)
        return result
    try:
        dev={}
        for name in ['baseline','control','plastic_lr4']+trial.CANDIDATES:
            dev[name]=execute('dev',1,name)
            if name=='control':
                mismatch={}
                for key,row in dev['baseline']['rows'].items():
                    other=dev[name]['rows'][key];assert row['ids']==other['ids'] and row['labels']==other['labels']
                    mismatch[key]=sum(a!=b for a,b in zip(row['predictions'],other['predictions']))
                e.write_json(run/'control-parity.json',mismatch)
                assert not any(mismatch.values()),'No-op control changed predictions'
        chosen={}
        for signal in ['support','stability']:
            candidates=[n for n in trial.CANDIDATES if trial.VARIANTS[n]['signal']==signal]
            chosen[signal]=max(candidates,key=lambda n:dev[n]['summary']['corrupt_mean'])
            for allocation in ['random','uniform']:
                name=chosen[signal]+'_'+allocation;dev[name]=execute('dev',1,name)
        original=dev['baseline']['summary'];strong=dev['plastic_lr4']['summary'];decisions={}
        for signal,name in chosen.items():
            score=dev[name]['summary'];gain=score['corrupt_mean']-strong['corrupt_mean']
            random_gain=score['corrupt_mean']-dev[name+'_random']['summary']['corrupt_mean']
            uniform_gain=score['corrupt_mean']-dev[name+'_uniform']['summary']['corrupt_mean']
            valid=(gain>=.002 and score['corrupt_mean']>=original['corrupt_mean']+.002 and random_gain>=.001
                   and uniform_gain>=.001 and score['clean']>=original['clean']-.005)
            decisions[name]={'eligible':valid,'gain_vs_lr4':gain,'gain_vs_random':random_gain,'gain_vs_uniform':uniform_gain}
        eligible=[n for n,d in decisions.items() if d['eligible']]
        selected=sorted(eligible,key=lambda n:decisions[n]['gain_vs_lr4'],reverse=True)[:1]
        diagnostics=['baseline','plastic_lr4']
        for name in chosen.values():diagnostics += [name,name+'_random',name+'_uniform']
        confirmation=['baseline','plastic_lr4',selected[0],selected[0]+'_random',selected[0]+'_uniform'] if selected else []
        selection={'frozen_utc':datetime.now(timezone.utc).isoformat(),'selected':selected,'best_by_signal':chosen,
            'decisions':decisions,'diagnostic_variants':diagnostics,'confirmation_variants':confirmation,
            'development':{n:r['summary'] for n,r in dev.items()},'method_sha256':hashes['experiments/ks50_tokens.py']}
        e.write_json(run/'selection.json',selection);print('SELECTION '+json.dumps(selection),flush=True)
        # Fixed one-seed diagnostics run even for negative development outcomes, without reselection.
        for name in diagnostics:execute('holdout',1,name)
        if selected:
            for seed in [2,3]:
                for name in confirmation:execute('holdout',seed,name)
            data=read(run/'reserved-data/data-status.json');assert data['state']=='complete'
            assert e.digest(run/'reserved-data/data-manifest.json')==data['manifest_sha256']
            e.write_json(run/'data-binding.json',{'manifest_sha256':data['manifest_sha256']})
            for seed in [1,2,3]:
                for name in confirmation:execute('holdout',seed,name,'reserved')
        assert all(e.digest(trial.ROOT/p)==sha for p,sha in hashes.items())
        state.update(state='complete',seconds=time.perf_counter()-started,selected=selected,
            hashes_reverified=True,finished_utc=datetime.now(timezone.utc).isoformat());save()
        (run/'exit-code').write_text('0\n')
    except BaseException:
        state.update(state='failed',error=traceback.format_exc());save();(run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
