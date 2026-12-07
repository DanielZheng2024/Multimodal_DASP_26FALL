"""Resume the frozen matrix after correcting the observation-only reranking diagnostic."""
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
      'diagnose_dual_redundancy.py','run_ks50_next.py','summarize_ks50_next.py',
      'dasp_roadmap.py','ks50_roadmap.py','ks50_adaptation.py','ks50_single.py',
      'ROADMAP_NEXT_PLAN.md','DASP_ROADMAP_REVISION_20261206.md']


def read(path):return json.loads(path.read_text())


def main(directory):
    trial.setup();run=Path(directory).resolve()
    protocol=read(run/'protocol.json');hashes=protocol['hashes']
    assert all(trial.evaluation.digest(trial.ROOT/n)==sha for n,sha in hashes.items())
    status=read(run/'status.json');assert status['state']=='failed'
    assert not (run/'status-attempt1.json').exists()
    shutil.copy2(run/'status.json',run/'status-attempt1.json')
    shutil.copy2(run/'exit-code',run/'exit-code-attempt1')
    shutil.copy2(run/'candidate-reranking.json',run/'candidate-reranking-attempt1.json')
    additions=['diagnose_candidate_sets_capture.py','run_ks50_next_resume.py']
    extension={'created_utc':datetime.now(timezone.utc).isoformat(),
        'reason':'The interleaved extra teacher forward diagnostic differed from the formal LR4 evaluation on one of 2988 corrupted predictions. Capture existing teacher and joint outputs using the unchanged evaluator; require exact parity. Preserve all algorithm settings, selection rules, completed results, and failed diagnostic.',
        'hashes':{n:trial.evaluation.digest(trial.ROOT/'experiments'/n) for n in additions}}
    trial.evaluation.write_json(run/'recovery-protocol.json',extension)
    for n in additions:shutil.copy2(trial.ROOT/'experiments'/n,run/'code'/n)
    status['recovery']={'previous_error':status.pop('error'),'previous_seconds':status['seconds']}
    status.update(state='running',resumed_utc=datetime.now(timezone.utc).isoformat())
    started=time.perf_counter()-status['seconds']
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
        if (run/(label+'.json')).exists():
            value=read(run/(label+'.json'));assert value['complete'];return value
        okay=execute('ks50_next.py',['--phase',phase,'--seed',str(seed),'--variant',name,'--run-dir',str(run)],label,critical)
        if not okay:return None
        value=read(run/(label+'.json'));assert value['complete']
        print('RESULT '+json.dumps({'label':label,**value['summary']}),flush=True)
        return value
    save()
    try:
        execute('diagnose_candidate_sets_capture.py',[str(run)],'candidate-reranking-capture')
        shutil.copy2(run/'candidate-reranking-corrected.json',run/'candidate-reranking.json')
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
        assert all(trial.evaluation.digest(trial.ROOT/'experiments'/n)==sha for n,sha in extension['hashes'].items())
        execute('summarize_ks50_next.py',[str(run)],'summary')
        status.update(state='complete',selected=selected,seconds=time.perf_counter()-started,
                      hashes_reverified=True,finished_utc=datetime.now(timezone.utc).isoformat());save()
        (run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc(),seconds=time.perf_counter()-started);save()
        (run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
