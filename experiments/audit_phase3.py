"""Final source fingerprints, historical controls and generated-media inventory."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def main(directory):
    run=Path(directory).resolve();root=run.parents[1]
    status=read(run/'status.json');summary=read(run/'summary.json');protocol=read(run/'protocol.json')
    assert status['state']=='complete' and summary['complete'] and (run/'exit-code').read_text().strip()=='0'
    hashes={p:digest(root/p)==sha for p,sha in protocol['hashes'].items()}
    hashes.update({p:digest(p)==sha for p,sha in protocol['auxiliary_hashes'].items()})
    assert all(hashes.values()),hashes
    assert digest(run/'thresholds-ks50.json')==protocol['threshold_sha256']
    assert digest(run/'thresholds-vggsound.json')==summary['selections']['transfer']['vgg_threshold_sha256']
    for dataset,splits in protocol['splits'].items():
        assert not set(splits['dev'])&set(splits['holdout']),dataset
        if 'unused' in splits:assert not set(splits['unused'])&(set(splits['dev'])|set(splits['holdout']))
    failed={j['label'] for j in status['jobs'] if j['state']=='failed'}
    assert failed==set(summary['failed_jobs'])
    assert all(j['state'] in ('complete','failed') for j in status['jobs'])
    numerical=read(run/'vgg-numerics-protocol.json') if (run/'vgg-numerics-protocol.json').exists() else None
    if numerical is not None:
        assert numerical['parent_protocol_sha256']==digest(run/'protocol.json')
        assert numerical['wrapper_sha256']==digest(root/'experiments/phase3_amp_entry.py')
        assert numerical['resumer_sha256']==digest(root/'experiments/resume_phase3_numerics.py')
        assert numerical['smoke_sha256']==digest(run/'vgg-amp-smoke.json')
        assert read(run/'vgg-amp-smoke.json')['complete']
        failed_logs=list((run/'recovery').glob('*/vggsound-vgg_transfer-1-baseline.log'))
        assert any(digest(p)==numerical['failed_log_sha256'] for p in failed_logs)

    def audit_numeric_policy(value):
        if numerical is not None and value['dataset']=='vggsound' and value['variant']!='source':
            assert value['numeric_policy']==numerical['policy']
            assert value['numeric_wrapper_sha256']==numerical['wrapper_sha256']
    aliases={'video_gaussian_noise':'video_gaussian','video_glass_blur':'video_glass','video_fog':'video_fog',
             'audio_gaussian_noise':'audio_gaussian','audio_traffic':'audio_traffic','audio_rain':'audio_rain','clean':'clean'}
    historical={}
    for name in ('baseline','plastic_lr4'):
        current=read(run/f'ks50-dual_dev-1-{name}.json')
        previous=read(run.parent/f'ks50-roadmap-next-20261206T110541Z/dev-1-{name}.json')
        for key,oldkey in aliases.items():
            a,b=current['rows'][key],previous['rows'][oldkey]
            assert a['ids']==b['ids'] and a['labels']==b['labels']
            historical[name+'/'+key]={'n':a['n'],'mismatches':sum(p!=q for p,q in zip(a['predictions'],b['predictions']))}
    write(run/'historical-parity.json',historical)
    observers={}
    for phase in ('continual_forward','continual_reverse'):
        a=read(run/f'ks50-{phase}-1-plastic_lr4.json')
        path=run/f'ks50-{phase}-1-shift_observer_lr4.json'
        if not path.exists():continue
        b=read(path)
        observers[phase]={k:sum(p!=q for p,q in zip(row['predictions'],b['rows'][k]['predictions'])) for k,row in a['rows'].items()}
    write(run/'observer-parity.json',observers)
    batches=updates=calibrations=resets=0;largest_error=0.;peaks=[];phases=Counter()
    for label in summary['results']:
        value=read(run/(label+'.json'));peaks.append(value['summary']['peak_MiB'])
        assert value['threshold_sha256']==digest(run/('thresholds-'+value['dataset']+'.json'))
        audit_numeric_policy(value)
        phases[value['dataset']+'/'+value['phase']]+=1
        for row in value['rows'].values():
            for b in row['batches']:
                batches+=1;updates+=b['optimizer_steps']
                assert b['optimizer_steps']==b.get('expected_optimizer_steps',0)
                if 'calibration' in b:
                    c=b['calibration'];error=abs(c['actual_relative_step']/c['target']-1)
                    assert error<=.1;largest_error=max(largest_error,error);calibrations+=1
                if 'plastic_reset' in b:resets+=1;assert b['plastic_reset']['optimizer_moments_cleared']
    media={}
    cache=root/'cache/phase3-media'
    media_paths=sorted(cache.rglob('*.jpg'))
    def hash_image(p):
        assert '.tmp.' not in p.name,p
        return p.relative_to(cache).as_posix(),{'bytes':p.stat().st_size,'sha256':digest(p)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count,(name,metadata) in enumerate(pool.map(hash_image,media_paths),1):
            media[name]=metadata
            if count%5000==0:
                print(json.dumps({'hashed_images':count,'total_images':len(media_paths)}),flush=True)
    write(run/'generated-media-manifest.json',{'root':str(cache),'files':media,
        'note':'Only newly generated deterministic image corruptions; existing media are reused, generated audio stays in memory.'})
    result={'complete':True,'verified_utc':datetime.now(timezone.utc).isoformat(),'input_hashes':hashes,
        'formal_jobs':summary['audited_jobs'],'jobs_by_phase':dict(phases),'conditions':summary['conditions'],
        'scored_instances':summary['scored_instances'],'batches':batches,'optimizer_steps':updates,'skipped_planned_updates':0,
        'calibrations':calibrations,'max_relative_calibration_error':largest_error,'plastic_resets':resets,
        'peak_allocated_MiB':max(peaks),'historical_predictions':sum(v['n'] for v in historical.values()),
        'historical_mismatches':sum(v['mismatches'] for v in historical.values()),
        'observer_mismatches':{p:sum(v.values()) for p,v in observers.items()},
        'generated_images':len(media),'generated_image_bytes':sum(v['bytes'] for v in media.values()),
        'failed_jobs':sorted(failed),'controller_seconds':status['seconds'],'audit_script_sha256':digest(__file__)}
    extra=run/'pair-audit'
    if extra.exists():
        extra_status=read(extra/'status.json');extra_summary=read(extra/'summary.json');binding=read(extra/'protocol.json')
        assert extra_status['state']=='complete' and extra_summary['complete']
        assert binding['parent_protocol_sha256']==digest(run/'protocol.json')
        assert binding['method_sha256']==digest(root/'experiments/dasp_phase3.py')
        assert binding['evaluator_sha256']==digest(root/'experiments/evaluate_phase3.py')
        assert binding['script_sha256']==digest(root/'experiments/run_dual_pair_audit.py')
        assert extra_summary['selection_unchanged'] and read(run/'dual-selection.json')['selected'] is None
        result['additional_pair_audit']={k:extra_summary[k] for k in ('formal_jobs','conditions','scored_instances')}
        result['total_formal_jobs']=result['formal_jobs']+extra_summary['formal_jobs']
        result['total_conditions']=result['conditions']+extra_summary['conditions']
        result['total_scored_instances']=result['scored_instances']+extra_summary['scored_instances']
        result['additional_pair_seconds']=extra_status['seconds']
    else:
        result['total_formal_jobs']=result['formal_jobs']
        result['total_conditions']=result['conditions']
        result['total_scored_instances']=result['scored_instances']
    recoveries=[]
    for base in (run,extra,run/'numeric-repeat',run/'modality-control',run/'vgg-ln-transfer'):
        for path in sorted((base/'recovery').glob('*/recovery.json')):
            note=read(path);verified=read(path.parent/'verification.json')
            assert verified['complete']
            resumers=[path.parent/name for name in ('resume_phase3.py','resume_phase3_numerics.py')]
            assert any(p.exists() and digest(p)==note['resumer_sha256'] for p in resumers)
            assert all(digest(base/name)==sha for name,sha in note['preserved_sha256'].items())
            partial_parity={}
            for partial in path.parent.glob('*.partial.json'):
                old=read(partial);current=read(base/partial.name.replace('.partial.json','.json'))
                for key,row in old['rows'].items():
                    other=current['rows'][key]
                    assert row['ids']==other['ids'] and row['labels']==other['labels']
                    partial_parity[partial.name+'/'+key]={'n':row['n'],
                        'mismatches':sum(p!=q for p,q in zip(row['predictions'],other['predictions']))}
            recoveries.append({'record':str(path.relative_to(run)),
                'preserved_files':len(note['preserved_sha256']),
                'prior_completed_job_seconds':note['prior_completed_job_seconds'],
                'interrupted_jobs':[j['label'] for j in note['interrupted_jobs']],
                'partial_parity':partial_parity})
    result['recoveries']=recoveries
    result['vgg_numeric_policy']=numerical['policy'] if numerical is not None else None
    result['completed_main_job_seconds']=sum(j.get('seconds',0) for j in status['jobs'] if j['state']=='complete')
    result['controller_seconds_scope']='Elapsed time of the resumed main controller' if recoveries else 'Elapsed time of the main controller'
    numeric=run/'numeric-repeat'
    if numeric.exists():
        numeric_status=read(numeric/'status.json');numeric_summary=read(numeric/'summary.json');binding=read(numeric/'protocol.json')
        assert numeric_status['state']=='complete' and numeric_summary['complete']
        assert binding['parent_protocol_sha256']==digest(run/'protocol.json')
        assert binding['method_sha256']==digest(root/'experiments/dasp_phase3.py')
        assert binding['evaluator_sha256']==digest(root/'experiments/evaluate_phase3.py')
        assert binding['script_sha256']==digest(root/'experiments/run_phase3_numeric_repeat.py')
        assert numeric_summary['selection_unchanged']
        result['numeric_repeat']={k:numeric_summary[k] for k in ('formal_jobs','conditions','scored_instances','comparisons')}
        result['total_formal_jobs']+=numeric_summary['formal_jobs']
        result['total_conditions']+=numeric_summary['conditions']
        result['total_scored_instances']+=numeric_summary['scored_instances']
        result['numeric_repeat_seconds']=numeric_status['seconds']
    matched=run/'modality-control'
    if matched.exists():
        matched_status=read(matched/'status.json');matched_summary=read(matched/'summary.json');binding=read(matched/'protocol.json')
        assert matched_status['state']=='complete' and matched_summary['complete']
        assert binding['parent_protocol_sha256']==digest(run/'protocol.json')
        assert binding['method_sha256']==digest(root/'experiments/dasp_phase3.py')
        assert binding['evaluator_sha256']==digest(root/'experiments/evaluate_phase3.py')
        assert binding['wrapper_sha256']==digest(root/'experiments/evaluate_phase3_modality_control.py')
        assert binding['script_sha256']==digest(root/'experiments/run_phase3_modality_control.py')
        assert matched_summary['selection_unchanged']
        result['matched_modality_control']={k:matched_summary[k] for k in ('formal_jobs','conditions','scored_instances','skipped')}
        result['total_formal_jobs']+=matched_summary['formal_jobs']
        result['total_conditions']+=matched_summary['conditions']
        result['total_scored_instances']+=matched_summary['scored_instances']
        result['matched_modality_seconds']=matched_status['seconds']
    transfer=run/'vgg-ln-transfer'
    if transfer.exists():
        transfer_status=read(transfer/'status.json');transfer_summary=read(transfer/'summary.json');binding=read(transfer/'protocol.json')
        assert transfer_status['state']=='complete' and transfer_summary['complete']
        assert binding['parent_protocol_sha256']==digest(run/'protocol.json')
        assert binding['method_sha256']==digest(root/'experiments/dasp_phase3.py')
        assert binding['evaluator_sha256']==digest(root/'experiments/evaluate_phase3.py')
        assert binding['wrapper_sha256']==digest(root/'experiments/evaluate_phase3_vgg_ln.py')
        assert binding['script_sha256']==digest(root/'experiments/run_phase3_vgg_ln.py')
        assert transfer_summary['selection_unchanged']
        result['additional_vgg_ln_transfer']={k:transfer_summary[k] for k in ('formal_jobs','conditions','scored_instances','skipped')}
        result['total_formal_jobs']+=transfer_summary['formal_jobs']
        result['total_conditions']+=transfer_summary['conditions']
        result['total_scored_instances']+=transfer_summary['scored_instances']
        result['additional_vgg_ln_seconds']=transfer_status['seconds']
    total_batches=batches;total_updates=updates;total_calibrations=calibrations
    audited_extra_jobs=audited_extra_conditions=audited_extra_instances=0
    for folder in ('pair-audit','numeric-repeat','modality-control','vgg-ln-transfer'):
        base=run/folder
        if not base.exists():continue
        for job in read(base/'status.json')['jobs']:
            assert job['state']=='complete',job
            value=read(base/(job['label']+'.json'))
            audit_numeric_policy(value)
            expected_threshold=digest(run/('thresholds-'+value['dataset']+'.json'))
            assert value['threshold_sha256']==expected_threshold
            assert digest(base/('thresholds-'+value['dataset']+'.json'))==expected_threshold
            assert value['complete'] and value['method_sha256']==protocol['hashes']['experiments/dasp_phase3.py']
            assert value['evaluator_sha256']==protocol['hashes']['experiments/evaluate_phase3.py']
            expected=set(protocol['splits'][value['dataset']][value['split']])
            audited_extra_jobs+=1;peaks.append(value['summary']['peak_MiB'])
            for row in value['rows'].values():
                assert set(row['ids'])==expected and len(row['ids'])==len(expected)==row['n']
                assert len(row['predictions'])==len(row['labels'])==row['n']
                assert row['correct']==sum(p==y for p,y in zip(row['predictions'],row['labels']))
                assert sum(b['n'] for b in row['batches'])==row['n']
                assert sum(b['correct'] for b in row['batches'])==row['correct']
                audited_extra_conditions+=1;audited_extra_instances+=row['n']
                for b in row['batches']:
                    assert b['optimizer_steps']==b.get('expected_optimizer_steps',0)
                    total_batches+=1;total_updates+=b['optimizer_steps']
                    if 'calibration' in b:
                        c=b['calibration'];error=abs(c['actual_relative_step']/c['target']-1)
                        assert error<=.1;largest_error=max(largest_error,error);total_calibrations+=1
    assert result['total_formal_jobs']==result['formal_jobs']+audited_extra_jobs
    assert result['total_conditions']==result['conditions']+audited_extra_conditions
    assert result['total_scored_instances']==result['scored_instances']+audited_extra_instances
    result.update(total_batches=total_batches,total_optimizer_steps=total_updates,total_calibrations=total_calibrations,
                  max_relative_calibration_error=largest_error,peak_allocated_MiB=max(peaks))
    write(run/'final-audit.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='input_hashes'}))


if __name__=='__main__':main(sys.argv[1])
