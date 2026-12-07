"""Fixed extra pair coverage after the frozen main run, without reselection."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import phase3_data as data
from summarize_phase3 import paired


def read(path):return json.loads(path.read_text())


def main(directory):
    data.setup();parent=Path(directory).resolve();run=parent/'pair-audit';run.mkdir(exist_ok=True)
    names=['source','baseline','plastic_lr4','pta','dual_lr4']
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),
        'purpose':'Complete the requested nine-pair coverage: six off-diagonal pairs, fixed dual_lr4 and four references. No reselection or parameter tuning; all main development candidates failed their gate.',
        'dataset':'ks50','split':'holdout','seed':1,'variants':names,
        'conditions':[k for k in data.DUALS if k not in data.DIAGONAL],
        'additional_checks':'Six single corruptions and clean are repeated on the same videos.',
        'parent_protocol_sha256':data.digest(parent/'protocol.json'),
        'method_sha256':data.digest(data.ROOT/'experiments/dasp_phase3.py'),
        'evaluator_sha256':data.digest(data.ROOT/'experiments/evaluate_phase3.py'),
        'script_sha256':data.digest(__file__)}
    assert not (run/'protocol.json').exists()
    data.write_json(run/'protocol.json',protocol)
    shutil.copy2(parent/'thresholds-ks50.json',run/'thresholds-ks50.json')
    (run/'code').mkdir(exist_ok=True);shutil.copy2(__file__,run/'code'/Path(__file__).name)
    status={'state':'waiting_for_main','jobs':[]};data.write_json(run/'status.json',status)
    try:
        while True:
            main_status=read(parent/'status.json')
            if main_status['state']=='complete':break
            if main_status['state']=='failed':raise RuntimeError('Main controller requires recovery before pair audit')
            time.sleep(5)
        status['state']='running';status['started_utc']=datetime.now(timezone.utc).isoformat();start=time.perf_counter()
        for name in names:
            label='ks50-dual_confirm-1-'+name
            args=[sys.executable,'-u','experiments/evaluate_phase3.py',str(run),'--dataset','ks50',
                  '--phase','dual_confirm','--seed','1','--variant',name]
            job={'label':label,'state':'running','argv':args};status['jobs'].append(job);data.write_json(run/'status.json',status)
            with (run/(label+'.log')).open('x') as log:
                p=subprocess.run(args,cwd=data.ROOT,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'4'})
            job.update(state='complete' if p.returncode==0 else 'failed',exit_code=p.returncode);data.write_json(run/'status.json',status)
            assert p.returncode==0,label
            value=read(run/(label+'.json'));print('RESULT '+json.dumps({'variant':name,**value['summary']}),flush=True)
        results={f'ks50-dual_confirm-1-{n}':read(run/f'ks50-dual_confirm-1-{n}.json') for n in names}
        for name,value in results.items():
            assert value['complete'] and value['method_sha256']==protocol['method_sha256']
            for key,row in value['rows'].items():
                reference=results['ks50-dual_confirm-1-plastic_lr4']['rows'][key]
                assert row['ids']==reference['ids'] and row['labels']==reference['labels']
                assert row['correct']==sum(p==y for p,y in zip(row['predictions'],row['labels']))
                assert len(row['ids'])==len(set(row['ids']))==row['n']==1968
                for b in row['batches']:assert b['optimizer_steps']==b.get('expected_optimizer_steps',0)
                if key=='clean' and value['variant']!='pta':assert row['predictions']==reference['predictions']
        comparison={ref:{group:paired(results,'ks50','dual_confirm','dual_lr4',ref,group) for group in ('dual','single')}
                    for ref in ('baseline','plastic_lr4','pta')}
        summary={'complete':True,'formal_jobs':len(results),'conditions':sum(len(v['rows']) for v in results.values()),
            'scored_instances':sum(r['n'] for v in results.values() for r in v['rows'].values()),
            'results':{n:v['summary'] for n,v in results.items()},'comparison':comparison,'selection_unchanged':True}
        data.write_json(run/'summary.json',summary)
        lines=['# 六组未参与选型组合的固定机制诊断','',
            '固定dual_lr4与Source/DASP/×4/PTA；每条件1,968既有留出视频、seed1。补齐九组双损覆盖，不改变主流程选型，不据此调参。','',
            '| 方法 | 双损均值 % | 单损均值 % | 干净 % |','| --- | ---: | ---: | ---: |']
        for name,value in results.items():
            s=value['summary'];lines.append(f'| {value["variant"]} | {s["dual_mean"]*100:.3f} | {s["single_mean"]*100:.3f} | {s["clean"]*100:.3f} |')
        lines+=['','按视频聚类配对bootstrap（5,000次）：','','```json',json.dumps(comparison,ensure_ascii=False,indent=2),'```']
        (run/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        assert data.digest(data.ROOT/'experiments/dasp_phase3.py')==protocol['method_sha256']
        assert data.digest(data.ROOT/'experiments/evaluate_phase3.py')==protocol['evaluator_sha256']
        status.update(state='complete',seconds=time.perf_counter()-start,finished_utc=datetime.now(timezone.utc).isoformat())
        data.write_json(run/'status.json',status);(run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc());data.write_json(run/'status.json',status)
        (run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
