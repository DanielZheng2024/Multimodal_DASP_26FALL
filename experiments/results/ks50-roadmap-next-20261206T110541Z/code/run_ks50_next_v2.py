"""Run the P1/P2/P3 matrix with parity-checked observation-only reranking."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import ks50_next as trial

CODE=['dasp_next.py','ks50_next.py','smoke_ks50_next.py','diagnose_candidate_sets.py',
      'diagnose_dual_redundancy.py','run_ks50_next_v2.py','summarize_ks50_next.py',
      'diagnose_candidate_sets_capture.py',
      'dasp_roadmap.py','ks50_roadmap.py','ks50_adaptation.py','ks50_single.py',
      'ROADMAP_NEXT_PLAN.md','DASP_ROADMAP_REVISION_20261206.md']


def read(path):return json.loads(path.read_text())


def main(directory):
    trial.setup();run=Path(directory).resolve()
    assert not (run/'protocol.json').exists()
    smoke=read(run/'smoke.json');assert smoke['complete']
    assert smoke['method_sha256']==trial.evaluation.digest(trial.ROOT/'experiments/dasp_next.py')
    assert read(run/'dual-routing.json')['complete']
    names=['experiments/'+n for n in CODE]+['methods/dasp.py','methods/base.py','models/cav_mae.py',
        'models/model.py','conf.py','cfgs/ks50_c/dasp.yaml','datasets/ks50_list/test_list.json',
        'datasets/data_loading.py','datasets/corruption_datasets.py','datasets/AudiosetDataset.py','ckpt/cav-mae-ft-ks50.pth']
    hashes={n:trial.evaluation.digest(trial.ROOT/n) for n in names}
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'variants':trial.VARIANTS,'hashes':hashes,
        'splits':trial.evaluation.original.video_split(),'conditions':trial.CONDITIONS,'batch_size':64,
        'development_seed':1,'confirmation_seeds':[1,2,3],
        'selection':'Choose the highest dev mean from each of LN and sets families; replay_history fixed. Dev must beat baseline and LR4 by >=0.2pp, each modality >=-0.2pp vs LR4, exact clean parity, and matched control by >=0.1pp. LN reference is external calibrated to the same target; sets reference is random Top5; replay reference is repeat_current. All family winners receive two-order dev stress, regardless of eligibility. Late average gain must be nonnegative vs LR4 and its control in both orders, each modality >=-0.2pp vs LR4. At most one eligible candidate confirmed, ranked by average late gain then dev gain.',
        'failed_candidates':'Nonfinite/skip/crash candidates are recorded with their partial outputs, excluded from selection; a control or audit failure stops the run.',
        'label_usage':'Offline diagnostics/scoring/selection; adaptation accepts input tensors only.',
        'holdout_scope':'Repeated existing-video confirmation; not an independent new test.'}
    trial.evaluation.write_json(run/'protocol.json',protocol)
    (run/'code').mkdir()
    for name in CODE:shutil.copy2(trial.ROOT/'experiments'/name,run/'code'/name)
    status={'state':'running','jobs':[],'started_utc':datetime.now(timezone.utc).isoformat()}
    started=time.perf_counter()
    def save():trial.evaluation.write_json(run/'status.json',status)
    def execute(script,args,label,critical=True):
        job={'label':label,'state':'running','argv':[sys.executable,'-u','experiments/'+script,*args]}
        status['jobs'].append(job);save();before=time.perf_counter()
        with (run/(label+'.log')).open('x') as log:
            p=subprocess.run(job['argv'],cwd=trial.ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
        job.update(state='complete' if p.returncode==0 else 'failed',exit_code=p.returncode,seconds=time.perf_counter()-before)
        save()
        if p.returncode and critical:raise RuntimeError('Failed required job: '+label)
        return p.returncode==0
    def evaluate(phase,seed,name,critical=True):
        label=f'{phase}-{seed}-{name}'
        okay=execute('ks50_next.py',['--phase',phase,'--seed',str(seed),'--variant',name,'--run-dir',str(run)],label,critical)
        if not okay:return None
        value=read(run/(label+'.json'));assert value['complete']
        print('RESULT '+json.dumps({'label':label,**value['summary']}),flush=True)
        return value
    save()
    try:
        development={}
        required={'baseline','control','plastic_lr4','external_p1','external_p3','random5','repeat_current'}
        for name in trial.VARIANTS:
            result=evaluate('dev',1,name,name in required)
            if result is not None:development[name]=result
            if name=='control':
                differences={}
                for key,row in development['baseline']['rows'].items():
                    other=result['rows'][key]
                    assert row['ids']==other['ids'] and row['labels']==other['labels']
                    differences[key]=sum(a!=b for a,b in zip(row['predictions'],other['predictions']))
                trial.evaluation.write_json(run/'control-parity.json',differences)
                assert not any(differences.values())
        execute('diagnose_candidate_sets_capture.py',[str(run)],'candidate-reranking-capture')
        shutil.copy2(run/'candidate-reranking-corrected.json',run/'candidate-reranking.json')
        rerank=read(run/'candidate-reranking.json')
        assert all(row['original_predictions']==development['plastic_lr4']['rows'][key]['predictions'] for key,row in rerank['rows'].items())
        winners={}
        for family in ('ln','sets','replay'):
            candidates=[n for n,p in trial.VARIANTS.items() if p['family']==family and n in development]
            if candidates:winners[family]=max(candidates,key=lambda n:development[n]['summary']['corrupt_mean'])
        decisions={}
        for family,name in winners.items():
            policy=trial.VARIANTS[name]
            control=f'external_p{round(policy["target"]*100)}' if family=='ln' else 'random5' if family=='sets' else 'repeat_current'
            score=development[name]['summary'];strong=development['plastic_lr4']['summary'];base=development['baseline']['summary']
            gains={side:score[side+'_mean']-strong[side+'_mean'] for side in ('corrupt','audio','video')}
            gains['baseline']=score['corrupt_mean']-base['corrupt_mean']
            gains['matched_control']=score['corrupt_mean']-development[control]['summary']['corrupt_mean']
            clean=development[name]['rows']['clean']['predictions']==development['baseline']['rows']['clean']['predictions']
            eligible=(min(gains['corrupt'],gains['baseline'])>=.002 and min(gains['audio'],gains['video'])>=-.002 and gains['matched_control']>=.001 and clean)
            decisions[name]={'family':family,'control':control,'gains':gains,'development_eligible':eligible}
        trial.evaluation.write_json(run/'development-selection.json',{'winners':winners,'decisions':decisions})
        stress_names=list(dict.fromkeys(['baseline','plastic_lr4',*winners.values(),*[v['control'] for v in decisions.values()]]))
        stress={}
        for phase in ('stress_forward','stress_reverse'):
            stress[phase]={n:evaluate(phase,1,n,n in required) for n in stress_names}
        selected=[]
        for name,d in decisions.items():
            stable=True;late=[]
            for phase,results in stress.items():
                if results[name] is None:
                    stable=False;d[phase]={'failed':True};continue
                score=results[name]['summary'];ref=results['plastic_lr4']['summary'];matched=results[d['control']]['summary']
                deltas={side:score[side+'_late']-ref[side+'_late'] for side in ('corrupt','audio','video')}
                deltas['matched_control']=score['corrupt_late']-matched['corrupt_late']
                stable=stable and min(deltas['corrupt'],deltas['matched_control'])>=0 and min(deltas['audio'],deltas['video'])>=-.002
                d[phase]=deltas;late.append(deltas['corrupt'])
            d['long_stream_pass']=stable;d['mean_late_gain']=sum(late)/len(late) if late else None
            if stable and d['development_eligible']:selected.append(name)
        selected=sorted(selected,key=lambda n:(decisions[n]['mean_late_gain'],decisions[n]['gains']['corrupt']),reverse=True)[:1]
        selection={'frozen_utc':datetime.now(timezone.utc).isoformat(),'variants':selected,'decisions':decisions,
                   'method_sha256':hashes['experiments/dasp_next.py']}
        trial.evaluation.write_json(run/'selection.json',selection)
        print('SELECTION '+json.dumps(selection),flush=True)
        if selected:
            for seed in (1,2,3):
                for name in ['baseline','plastic_lr4',*selected]:evaluate('holdout',seed,name)
        assert all(trial.evaluation.digest(trial.ROOT/n)==sha for n,sha in hashes.items())
        execute('summarize_ks50_next.py',[str(run)],'summary')
        status.update(state='complete',selected=selected,seconds=time.perf_counter()-started,
                      hashes_reverified=True,finished_utc=datetime.now(timezone.utc).isoformat());save()
        (run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc(),seconds=time.perf_counter()-started);save()
        (run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
