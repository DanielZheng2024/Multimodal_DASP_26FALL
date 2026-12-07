"""Real-input prequential, gradient and state-transition checks."""
import gc
import json
from pathlib import Path
import sys
import torch
import phase3_data as data
import evaluate_phase3 as evaluation
from dasp_phase3 import VARIANTS


def main(directory):
    data.setup();run=Path(directory)
    inputs={}
    keys=['dual_gaussian_noise_gaussian_noise','audio_gaussian_noise','video_gaussian_noise','clean','video_fog']
    for key in keys:
        loader,_=data.loader('ks50',data.CONDITIONS[key]);audio,video,_=next(iter(loader))
        inputs[key]=(audio,video)
    records={}
    for name in VARIANTS:
        cfg,model=evaluation.make_model('ks50',1,name,run)
        initial={n:p.detach().clone() for n,p in model.model.named_parameters() if p.requires_grad}
        steps=[0]
        def count(*_):steps[0]+=1
        hook=model.optimizer.register_step_post_hook(count) if model.optimizer else None
        records[name]={}
        for key in keys[:4]:
            model.reset();x=tuple(t.cuda() for t in inputs[key])
            if name!='source':
                with torch.enable_grad(),torch.amp.autocast('cuda'):
                    before,loss,update=model.loss_calculation(x)
                    expected=before.detach().clone()
                    del before,loss
            old=steps[0]
            with torch.no_grad():out=model(x)
            assert torch.isfinite(out).all()
            if name!='source':assert torch.equal(out.detach(),expected),(name,key,'preupdate prediction')
            detail=dict(getattr(model,'last',{}));actual=steps[0]-old
            assert actual==detail.get('expected_optimizer_steps',0),(name,key,actual,detail)
            if VARIANTS[name].get('absolute'):
                if key=='clean':assert actual==0
                if detail['gate']=='both':
                    assert detail['kl']==0
                    for side in ('a','v'):
                        p=getattr(model.model,'external_adapter_'+side).weight
                        assert not torch.equal(p,initial['external_adapter_'+side+'.weight'])
                    for n,p in model.model.named_parameters():
                        if n.startswith('internal_adapter'):assert torch.equal(p,initial[n]),n
            if 'calibration' in detail:
                c=detail['calibration'];assert abs(c['actual_relative_step']/c['target']-1)<=.10
            records[name][key]={'optimizer_steps':actual,**detail}
            model.reset()
            for n,p in model.model.named_parameters():
                if n in initial:assert torch.equal(p,initial[n]),n
        if VARIANTS[name].get('shift'):
            model.reset();after_update={};events=[]
            def snapshot(*_):
                after_update.clear()
                for n,p in model.model.named_parameters():
                    if 'adapter' in n:after_update[n]=p.detach().clone()
            state_hook=model.optimizer.register_step_post_hook(snapshot)
            for key in ['video_gaussian_noise']*4+['video_fog']*4:
                model(tuple(t.cuda() for t in inputs[key]))
                if 'plastic_reset' in model.last:
                    event=model.last['plastic_reset'];side=event['side'];events.append(event)
                    for n,p in model.model.named_parameters():
                        if n in after_update:
                            expected=after_update[n]*(.25 if n.startswith('external_adapter_'+side) else 1)
                            assert torch.equal(p,expected),n
                            if n.startswith('external_adapter_'+side):assert p not in model.optimizer.state
            if VARIANTS[name]['shift']!='observe':assert events,name
            records[name]['reset_events']=events;state_hook.remove()
        if hook:hook.remove()
        del model,initial,out;gc.collect();torch.cuda.empty_cache()
        print('SMOKE '+json.dumps({'variant':name,'passed':True}),flush=True)
    data.write_json(run/'smoke.json',{'complete':True,'records':records,
        'method_sha256':data.digest(data.ROOT/'experiments/dasp_phase3.py')})


if __name__=='__main__':main(sys.argv[1])
