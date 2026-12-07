"""Frozen staged dual, continual, closure and cross-task experiment controller."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import phase3_data as data
from dasp_phase3 import DUAL_VARIANTS, VARIANTS

CODE = ['phase3_data.py','calibrate_phase3.py','dasp_phase3.py','evaluate_phase3.py','smoke_phase3.py',
        'run_phase3.py','summarize_phase3.py','PHASE3_PLAN.md','DASP_ROADMAP_PHASE3_20261206.md',
        'dasp_next.py','dasp_roadmap.py','ks50_adaptation.py','ks50_single.py']


def read(path):return json.loads(path.read_text())


def main(directory):
    data.setup();run=Path(directory).resolve()
    assert not (run/'protocol.json').exists()
    assert read(run/'smoke.json')['complete']
    assert read(run/'smoke.json')['method_sha256']==data.digest(data.ROOT/'experiments/dasp_phase3.py')
    assert read(run/'routing-validation-ks50.json')['complete']
    paths=['experiments/'+n for n in CODE]+['methods/dasp.py','methods/base.py','methods/pta.py','methods/source.py',
        'models/cav_mae.py','models/model.py','conf.py','cfgs/ks50_c/dasp.yaml','cfgs/ks50_c/pta.yaml',
        'cfgs/vggsound_c/dasp.yaml','cfgs/vggsound_c/pta.yaml','datasets/data_loading.py','datasets/corruption_datasets.py',
        'datasets/AudiosetDataset.py','datasets/ks50_list/test_list.json','datasets/vggsound_list/test_list.json',
        'ckpt/cav-mae-ft-ks50.pth','ckpt/cav-mae-ft-vgg.pth','preprocess/make_corruptions_image.py','preprocess/make_corruptions_audio.py']
    hashes={p:data.digest(data.ROOT/p) for p in paths}
    auxiliary={str(p):data.digest(p) for p in [Path('/workspace/DASP/prep')/n for n in ('fast_glass.py','glass_kernel.c','glass_kernel.so')]}
    for p in (data.ROOT/'preprocess/noisy_audios').glob('*.wav'):auxiliary[str(p)]=data.digest(p)
    for p in (data.ROOT/'preprocess/frost_images').iterdir():
        if p.is_file():auxiliary[str(p)]=data.digest(p)
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'variants':VARIANTS,'hashes':hashes,
        'auxiliary_hashes':auxiliary,'splits':{d:data.splits(d) for d in ('ks50','vggsound')},
        'conditions':data.CONDITIONS,'diagonal_development':data.DIAGONAL,
        'threshold_sha256':data.digest(run/'thresholds-ks50.json'),
        'selection_rules':'PHASE3_PLAN.md frozen in code/',
        'label_usage':'Split stratification, offline diagnostics and scoring only; online methods receive audio/video tensors.',
        'prior_exposure':'All KS50 severity5 pairings had source diagnostics; six off-diagonals are not used for this round method selection. Existing KS50 holdout was used in earlier rounds.'}
    data.write_json(run/'protocol.json',protocol)
    for n in CODE:
        target=run/'code'/n
        if target.exists():assert data.digest(target)==data.digest(data.ROOT/'experiments'/n),n
        else:shutil.copy2(data.ROOT/'experiments'/n,target)
    status={'state':'running','stage':'dual','jobs':[],'started_utc':datetime.now(timezone.utc).isoformat()}
    started=time.perf_counter()
    def save():data.write_json(run/'status.json',status)
    def execute(script,args,label,critical=True):
        job={'label':label,'state':'running','argv':[sys.executable,'-u','experiments/'+script,*args]}
        status['jobs'].append(job);save();before=time.perf_counter()
        with (run/(label+'.log')).open('x') as log:
            process=subprocess.run(job['argv'],cwd=data.ROOT,stdout=log,stderr=subprocess.STDOUT,
                                   env={**os.environ,'OMP_NUM_THREADS':'4'})
        job.update(state='complete' if process.returncode==0 else 'failed',exit_code=process.returncode,
                   seconds=time.perf_counter()-before);save()
        if process.returncode and critical:raise RuntimeError('Required job failed: '+label)
        return process.returncode==0
    def evaluate(dataset,phase,seed,name,critical=True):
        label=f'{dataset}-{phase}-{seed}-{name}'
        okay=execute('evaluate_phase3.py',[str(run),'--dataset',dataset,'--phase',phase,'--seed',str(seed),'--variant',name],label,critical)
        if not okay:return None
        result=read(run/(label+'.json'));assert result['complete']
        print('RESULT '+json.dumps({'label':label,**result['summary']}),flush=True)
        return result
    def matched_rows(value,reference):
        for key,row in value['rows'].items():
            other=reference['rows'][key]
            assert row['ids']==other['ids'] and row['labels']==other['labels']
    def clean_parity(value,reference):return value['rows']['clean']['predictions']==reference['rows']['clean']['predictions']
    save()
    try:
        refs=['source','baseline','plastic_lr4','pta']
        development={n:evaluate('ks50','dual_dev',1,n,n in refs) for n in DUAL_VARIANTS}
        top_reference=max(development[n]['summary']['dual_mean'] for n in refs)
        eligible=[];decisions={}
        for name,value in development.items():
            if name in refs or value is None:continue
            reference=development['plastic_lr4' if VARIANTS[name]['plastic_lr']==4 else 'baseline']
            matched_rows(value,reference);score=value['summary']
            gains={s:score[s+'_mean']-reference['summary'][s+'_mean'] for s in ('single','audio','video')}
            gains['dual_vs_best_reference']=score['dual_mean']-top_reference
            okay=gains['dual_vs_best_reference']>=.01 and min(gains['audio'],gains['video'])>=-.002 and clean_parity(value,development['source'])
            decisions[name]={'eligible':okay,'gains':gains,'single_reference':reference['variant']}
            if okay:eligible.append(name)
        selected=max(eligible,key=lambda n:development[n]['summary']['dual_mean']) if eligible else None
        dual_selection={'selected':selected,'decisions':decisions,'frozen_utc':datetime.now(timezone.utc).isoformat()}
        data.write_json(run/'dual-selection.json',dual_selection);print('DUAL_SELECTION '+json.dumps(dual_selection),flush=True)
        if selected:
            status['stage']='dual_confirm';save()
            for seed in (1,2,3):
                for name in [*refs,selected]:evaluate('ks50','dual_confirm',seed,name)

        status['stage']='continual';save()
        names=['source','baseline','plastic_lr4','shift_observer_lr4','shift_reset_lr4','periodic_reset_lr4']
        continual={phase:{n:evaluate('ks50',phase,1,n,n in refs) for n in names} for phase in ('continual_forward','continual_reverse')}
        stable=True;deltas={}
        for phase,results in continual.items():
            value=results['shift_reset_lr4'];periodic=results['periodic_reset_lr4']
            if value is None or periodic is None:stable=False;continue
            score=value['summary'];reference=results['plastic_lr4']['summary']
            d={s:score[s+'_mean']-reference[s+'_mean'] for s in ('corrupt','audio','video')}
            d['periodic']=score['corrupt_mean']-periodic['summary']['corrupt_mean'];deltas[phase]=d
            stable=stable and d['corrupt']>=.002 and min(d['audio'],d['video'])>=-.002
        stable=stable and len(deltas)==2 and sum(d['periodic'] for d in deltas.values())/2>=.001
        data.write_json(run/'continual-selection.json',{'selected':'shift_reset_lr4' if stable else None,'deltas':deltas})
        if stable:
            for phase in ('continual_confirm_forward','continual_confirm_reverse'):
                for name in ('plastic_lr4','shift_reset_lr4','periodic_reset_lr4'):evaluate('ks50',phase,1,name)

        status['stage']='closure';save()
        closure={n:evaluate('ks50','closure_dev',1,n,n in refs) for n in ('baseline','plastic_lr4','ln4_p3_ext1','ln4_p3_ext4','ln4_p3_modality_lr')}
        candidates=[n for n in ('ln4_p3_ext4','ln4_p3_modality_lr') if closure[n] is not None]
        winner=max(candidates,key=lambda n:closure[n]['summary']['single_mean']) if candidates else None
        closure_selection={'winner':winner,'selected':None}
        if winner:
            score=closure[winner]['summary'];ref=closure['plastic_lr4']['summary'];base=closure['baseline']['summary']
            gain={s:score[s+'_mean']-ref[s+'_mean'] for s in ('single','audio','video')}
            okay=min(gain['single'],score['single_mean']-base['single_mean'])>=.002 and min(gain['audio'],gain['video'])>=-.002 and clean_parity(closure[winner],closure['baseline'])
            closure_selection.update(development_eligible=okay,development_gains=gain)
            if okay:
                for phase in ('closure_stress_forward','closure_stress_reverse'):
                    results={n:evaluate('ks50',phase,1,n) for n in ('baseline','plastic_lr4',winner)}
                    delta=results[winner]['summary']['stream_late']-results['plastic_lr4']['summary']['stream_late']
                    closure_selection[phase]=delta;okay=okay and delta>=0
                if okay:closure_selection['selected']=winner
        data.write_json(run/'closure-selection.json',closure_selection)
        if closure_selection['selected']:
            for seed in (1,2,3):
                for name in ('baseline','plastic_lr4',winner):evaluate('ks50','closure_confirm',seed,name)

        status['stage']='vggsound';save()
        execute('calibrate_phase3.py',[str(run),'--dataset','vggsound'],'calibration-vggsound')
        transferred=selected or 'dual_lr4'
        data.write_json(run/'transfer-selection.json',{'variant':transferred,'selected_on_ks50':selected is not None,
            'fallback':'dual_lr4 preregistered if no KS50 dual candidate passes','vgg_threshold_sha256':data.digest(run/'thresholds-vggsound.json')})
        for phase in ('vgg_transfer','vgg_confirm'):
            for name in [*refs,transferred]:evaluate('vggsound',phase,1,name)
        for name in ('plastic_lr4','shift_reset_lr4','periodic_reset_lr4'):evaluate('vggsound','continual_forward',1,name)
        assert all(data.digest(data.ROOT/p)==sha for p,sha in hashes.items())
        assert all(data.digest(p)==sha for p,sha in auxiliary.items())
        status['stage']='summary';save()
        execute('summarize_phase3.py',[str(run)],'summary')
        status.update(state='complete',seconds=time.perf_counter()-started,hashes_reverified=True,
                      finished_utc=datetime.now(timezone.utc).isoformat());save()
        (run/'exit-code').write_text('0\n')
    except Exception:
        status.update(state='failed',error=traceback.format_exc(),seconds=time.perf_counter()-started);save()
        (run/'exit-code').write_text('1\n');raise


if __name__=='__main__':main(sys.argv[1])
