"""P4: source-only forward diagnosis of absolute and relative redundancy."""
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

import ks50_roadmap as pilot
from methods.dasp import calculate_redundancy_with_filter


def main(directory):
    pilot.setup()
    run = Path(directory).resolve()
    assert not (run/'dual-routing.json').exists()
    cfg, model = pilot.make_model(1, 'baseline')
    conditions = {'clean': {}}
    conditions.update({k:v for k,v in pilot.CONDITIONS.items() if k!='clean'})
    for audio, video in itertools.product(('gaussian_noise','traffic','rain'), ('gaussian_noise','glass_blur','fog')):
        conditions[f'dual_{audio}_{video}'] = {'audio':audio,'video':video}
    binding={'script_sha256':pilot.evaluation.digest(__file__),'conditions':conditions,
             'split':'dev','batch_size':64,'model_updates':0,'threshold_rule':'Per-modality maximum clean-development redundancy + 0.005; descriptive calibration on the same development set.'}
    pilot.evaluation.write_json(run/'dual-routing-protocol.json',binding)
    ids=set(pilot.evaluation.original.video_split()['dev'])
    rows={};start=time.perf_counter()
    for key,condition in conditions.items():
        loader=pilot.evaluation.get_test_loader(setting='reset_each_shift',adaptation='dasp',dataset_name='ks50',
            data_root_dir=cfg.DATA_DIR,domain_name=condition,domain_names_all=list(conditions.values()),
            severity=5 if condition else 0,num_examples=-1,rng_seed=1,batch_size=64,workers=4)
        loader.dataset.samples=[x for x in loader.dataset.samples if x['video_id'] in ids]
        order=[s['video_id'] for s in loader.dataset.samples]
        assert set(order)==ids
        batches=[]
        for audio,video,labels in loader:
            with torch.no_grad(),torch.amp.autocast('cuda'):
                joint,za,zv,ha,hv=model.model.module(audio.cuda(),video.cuda(),'tta')
                ra,rv=calculate_redundancy_with_filter(ha,hv)
                qa=model.model.module.mlp_head(ha)
                qv=model.model.module.mlp_head(hv)
            ya,yv,yj=(x.argmax(1).cpu() for x in (qa,qv,joint))
            good=yv if ra>rv else ya
            batches.append({'n':len(labels),'r_audio':ra,'r_video':rv,'skip':abs(ra-rv)<=model.delta,
                'audio_correct':int(ya.eq(labels).sum()),'video_correct':int(yv.eq(labels).sum()),
                'joint_correct':int(yj.eq(labels).sum()),'relative_reliable_correct':int(good.eq(labels).sum())})
        rows[key]={'condition':condition,'ids':order,'batches':batches}
        print('ROUTING '+json.dumps({'condition':key,'skip_batches':sum(b['skip'] for b in batches)}),flush=True)
        pilot.evaluation.write_json(run/'dual-routing.partial.json',rows)
    thresholds={s:max(b['r_'+s] for b in rows['clean']['batches'])+.005 for s in ('audio','video')}
    summary={}
    for key,row in rows.items():
        b=row['batches'];n=sum(x['n'] for x in b)
        quadrants={'clean':0,'audio':0,'video':0,'both':0}
        correct_route=0
        truth='both' if len(row['condition'])==2 else next(iter(row['condition']),'clean')
        for x in b:
            a=x['r_audio']>thresholds['audio'];v=x['r_video']>thresholds['video']
            quadrant='both' if a and v else 'audio' if a else 'video' if v else 'clean'
            quadrants[quadrant]+=1;correct_route+=int(quadrant==truth)
        summary[key]={'n':n,'skip_fraction':sum(x['skip'] for x in b)/len(b),
            'absolute_quadrants':quadrants,'absolute_route_accuracy':correct_route/len(b),
            **{name:sum(x[name+'_correct'] for x in b)/n for name in ('audio','video','joint','relative_reliable')},
            **{s+'_redundancy_quantiles':np.quantile([x['r_'+s] for x in b],[0,.25,.5,.75,1]).tolist() for s in ('audio','video')}}
    assert not model.optimizer.state
    pilot.evaluation.write_json(run/'dual-routing.json',{'complete':True,'protocol':binding,'thresholds':thresholds,
        'seconds':time.perf_counter()-start,'summary':summary,'rows':rows})
    (run/'dual-routing.partial.json').unlink()


if __name__=='__main__':main(sys.argv[1])
