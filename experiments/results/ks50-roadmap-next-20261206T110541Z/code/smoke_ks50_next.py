"""Real-batch gradient, calibration, replay, and set-loss invariants."""
import gc
import json
from pathlib import Path
import sys
import torch
import ks50_next as trial
from dasp_next import candidate_mask, set_objectives


def mathematics():
    torch.manual_seed(32)
    x=torch.randn(4,50,requires_grad=True)
    q=torch.randn(4,50,requires_grad=True).softmax(1)
    full=torch.ones_like(x,dtype=torch.bool)
    loss,entropy=set_objectives(x,full)
    assert torch.allclose(loss,torch.zeros_like(loss),atol=1e-6)
    expected=-(x.softmax(1)*x.log_softmax(1)).sum(1)
    assert torch.allclose(entropy,expected,atol=1e-6)
    single=torch.zeros_like(full);single[:,3]=True
    _,entropy=set_objectives(x,single);assert torch.equal(entropy,torch.zeros_like(entropy))
    for mode in ('top5','nucleus','random'):
        gen=torch.Generator().manual_seed(5)
        mask=candidate_mask(q,mode,gen)
        assert mask.any(1).all() and not mask.requires_grad
        if mode=='nucleus':assert (q.detach().masked_fill(~mask,0).sum(1)>=.90-1e-6).all()
        else:assert (mask.sum(1)==5).all()
        loss,entropy=set_objectives(x,mask)
        gradient=torch.autograd.grad((loss+entropy).mean(),x)[0]
        assert torch.isfinite(gradient).all()
    return {'full_set_loss_zero':True,'singleton_conditional_entropy_zero':True,
            'set_gradients_finite':True,'nucleus_mass_at_least_090':True}


def main(directory):
    trial.setup();run=Path(directory)
    checks=mathematics()
    cfg=trial.evaluation.cfg.clone();cfg.merge_from_file(str(trial.evaluation.original.CONFIG))
    inputs={}
    for key in ('video_gaussian','audio_gaussian','clean'):
        loader,_=trial.make_loader(cfg,key)
        inputs[key]=[(a,v) for i,(a,v,_) in enumerate(loader) if i<4]
    records={};reference={}
    for name in trial.VARIANTS:
        _,model=trial.make_model(1,name)
        initial={n:p.detach().clone() for n,p in model.model.named_parameters()
                 if 'adapter' in n or n in getattr(model,'ln_names',set())}
        records[name]={}
        for key,sequence in inputs.items():
            model.reset();x=tuple(t.cuda() for t in sequence[0])
            with torch.enable_grad(),torch.amp.autocast('cuda'):
                pre,_,_=model.loss_calculation(x);pre=pre.detach().clone()
            model.reset();out=model(x)
            assert torch.equal(out,pre),f'Prediction timing: {name}/{key}'
            if name=='baseline':reference[key]=out.argmax(1).clone()
            assert torch.equal(out.argmax(1),reference[key]),f'Initialization: {name}/{key}'
            detail=dict(getattr(model,'last',{}))
            if key=='clean':
                assert all(torch.equal(p,initial[n]) for n,p in model.model.named_parameters() if n in initial)
            elif name!='baseline':
                side='v' if key.startswith('video') else 'a'
                assert detail['gate']==side and detail['optimizer_steps']==1
                for n,p in model.model.named_parameters():
                    if n in model.ln_names:
                        changed=not torch.equal(p,initial[n])
                        assert changed==n.startswith(f'module.blocks_{side}.'),n
                    if trial.VARIANTS[name].get('plastic_lr',1)==0 and n.startswith('external_adapter_'):
                        assert torch.equal(p,initial[n]),n
                if trial.VARIANTS[name].get('calibrate'):
                    c=model.calibrations[side]
                    assert abs(c['actual_relative_step']-c['target'])<=max(.0002,c['target']*.10)
                    saved=dict(model.calibrations)
                    model(x);assert model.calibrations==saved
                    assert model.last['r_audio']==detail['r_audio'] and model.last['r_video']==detail['r_video']
                    other='audio_gaussian' if side=='v' else 'video_gaussian'
                    model(tuple(t.cuda() for t in inputs[other][0]))
                    assert set(model.calibrations)=={'a','v'}
                if trial.VARIANTS[name].get('replay'):
                    for values in sequence[1:4]:
                        x=tuple(t.cuda() for t in values)
                        with torch.enable_grad(),torch.amp.autocast('cuda'):
                            pre,_,_=model.loss_calculation(x);pre=pre.detach().clone()
                        out=model(x)
                        assert torch.equal(out,pre)
                        assert model.last['optimizer_steps']==3 and model.last['encoder_calls']==1
                    assert model.actual_steps==10 and len(model.history)==2
                count=model.actual_steps
                clean=model(tuple(t.cuda() for t in inputs['clean'][0]))
                assert torch.equal(clean.argmax(1),reference['clean']) and model.actual_steps==count
            records[name][key]=detail
            model.reset()
            assert not model.optimizer.state
            assert all(torch.equal(p,initial[n]) for n,p in model.model.named_parameters() if n in initial)
            if name!='baseline':assert not model.calibrations and not model.history
        print('SMOKE '+json.dumps({'variant':name,'passed':True}),flush=True)
        del model,initial,pre,out,x
        gc.collect();torch.cuda.empty_cache()
    trial.evaluation.write_json(run/'smoke.json',{'complete':True,'mathematics':checks,'records':records,
        'method_sha256':trial.evaluation.digest(trial.ROOT/'experiments/dasp_next.py')})


if __name__=='__main__':main(sys.argv[1])
