"""Independent token-reliability experiment; no baseline source/config edits."""
import argparse
import gc
import json
import logging
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
import ks50_mechanisms as base

ROOT=base.ROOT
evaluation=base.evaluation
SUITES={
    'original':{k:{'domain':v,'severity':5 if v else 0} for k,v in evaluation.original.CONDITIONS.items()},
    'reserved':{'video_shot_s5':{'domain':{'video':'shot_noise'},'severity':5},
                'audio_gaussian_s3':{'domain':{'audio':'gaussian_noise'},'severity':3},
                'clean':{'domain':{},'severity':0}},
}
VARIANTS={
    'baseline':{'kind':'baseline','plastic_lr_mult':1.,'signal':'none','mode':'none','allocation':'none'},
    'control':{'kind':'baseline','plastic_lr_mult':1.,'signal':'none','mode':'none','allocation':'none'},
    'plastic_lr4':{'kind':'baseline','plastic_lr_mult':4.,'signal':'none','mode':'none','allocation':'none'},
}
for signal in ['support','stability']:
    for mode in ['pool','attention','both']:
        for allocation in ['rank','random','uniform']:
            name=f'{signal}_{mode}'+('' if allocation=='rank' else '_'+allocation)
            VARIANTS[name]={'kind':'baseline','plastic_lr_mult':4.,'signal':signal,'mode':mode,'allocation':allocation}
CANDIDATES=[n for n,p in VARIANTS.items() if p['allocation']=='rank']


def allocate_weights(scores,allocation,generator):
    """All allocations have exactly the same damaged-side total weight."""
    n=scores.shape[1];keep=n//2
    if allocation=='uniform':
        return torch.full_like(scores,.5+.5*keep/n)
    ordering=scores if allocation=='rank' else torch.rand(scores.shape,device=scores.device,generator=generator)
    index=ordering.argsort(dim=1,descending=True,stable=True)[:,:keep]
    weights=torch.full_like(scores,.5);weights.scatter_(1,index,1.)
    return weights.detach()


class TokenDASP(base.MechanismDASP):
    def __init__(self,settings,model,policy):
        super().__init__(settings,model,policy)
        self._weak_rng=torch.Generator(device=self.device)
        self._random_rng=torch.Generator(device=self.device)
        self._seed=int(settings.RNG_SEED)
        self._clear_tokens()
        net=self.model.module
        self._original_encoder=net.forward_encoder
        def capture(a,v):
            result=self._original_encoder(a,v)
            self._raw_tokens=tuple(x.detach() for x in result)
            return result
        net.forward_encoder=capture
        original_decode=net.forward_decoder
        def decode(x):
            if self.policy['signal']=='none' or self.last_gate is None or x.shape[1]!=708:
                return original_decode(x)
            if self._weights is None:self._make_weights()
            self._weighted_joint=True
            try:return original_decode(x)
            finally:self._weighted_joint=False
        net.forward_decoder=decode
        original_norm=net.norm.forward
        def normalize(x):
            result=original_norm(x)
            if self._weighted_joint and self.policy['mode'] in ['pool','both']:
                assert result.shape[1]==self._weights.shape[1]
                scale=self._weights*(result.shape[1]/self._weights.sum(1,keepdim=True))
                result=result*scale.to(result.dtype).unsqueeze(-1)
            return result
        net.norm.forward=normalize
        for block in net.blocks_u:
            attention=block.attn;original=attention.forward
            def weighted_attention(x,return_attn=False,_a=attention,_original=original):
                if not self._weighted_joint or self.policy['mode'] not in ['attention','both']:
                    return _original(x,return_attn)
                b,n,c=x.shape
                qkv=_a.qkv(x).reshape(b,n,3,_a.num_heads,_a.head_dim).permute(2,0,3,1,4)
                q,k,v=qkv.unbind(0);q,k=_a.q_norm(q),_a.k_norm(k)
                bias=self._weights.log().to(q.dtype)[:,None,None,:]
                if _a.fused_attn and not return_attn:
                    out=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,
                        dropout_p=_a.attn_drop.p if _a.training else 0.)
                    weights=None
                else:
                    weights=((q*_a.scale)@k.transpose(-2,-1)+bias).softmax(-1)
                    weights=_a.attn_drop(weights);out=weights@v
                out=out.transpose(1,2).reshape(b,n,c)
                return _a.proj_drop(_a.proj(out)),weights if return_attn else None
            attention.forward=weighted_attention

    def _clear_tokens(self):
        self._raw_tokens=None;self._current_input=None;self._weights=None;self._weighted_joint=False
        self._weak_rng.manual_seed(self._seed+71001);self._random_rng.manual_seed(self._seed+91001)

    def reset(self):
        super().reset()
        if hasattr(self,'_weak_rng'):self._clear_tokens()
        self.last_gate=None

    @torch.no_grad()
    def _make_weights(self):
        raw_a,raw_v=self._raw_tokens
        bad=raw_a if self.last_gate=='a' else raw_v
        weak_calls=0
        if self.policy['signal']=='support':
            block=self.model.module.blocks_u[0];attention=block.attn
            tokens=block.norm1(torch.cat((raw_a,raw_v),1))
            b,n,_=tokens.shape
            qkv=attention.qkv(tokens).reshape(b,n,3,attention.num_heads,attention.head_dim).permute(2,0,3,1,4)
            q,k,_=qkv.unbind(0);q,k=attention.q_norm(q),attention.k_norm(k)
            query=q[:,:,512:] if self.last_gate=='a' else q[:,:,:512]
            key=k[:,:,:512] if self.last_gate=='a' else k[:,:,512:]
            # Learned fusion queries/keys; no classifier labels or teacher pseudo-labels.
            with torch.amp.autocast('cuda',enabled=False):
                scores=((query.float()*attention.scale)@key.float().transpose(-2,-1)).softmax(-1).mean((1,2))
        else:
            a,v=self._current_input;source=a if self.last_gate=='a' else v
            dims=tuple(range(1,source.ndim))
            rms=source.float().square().mean(dims,keepdim=True).sqrt().clamp_min(1e-3)
            perturbation=torch.randn(source.shape,device=source.device,dtype=torch.float32,generator=self._weak_rng)
            weak=source+(.02*rms*perturbation).to(source.dtype)
            weak_a,weak_v=self._original_encoder(weak if self.last_gate=='a' else a,weak if self.last_gate=='v' else v)
            other=weak_a if self.last_gate=='a' else weak_v
            with torch.amp.autocast('cuda',enabled=False):
                difference=(bad.float()-other.float()).square().mean(-1)
                content=(bad.float()-bad.float().mean(1,keepdim=True)).square().mean(-1)
                scores=-difference/(content+1e-6)
            weak_calls=1
        assert torch.isfinite(scores).all()
        damaged=allocate_weights(scores,self.policy['allocation'],self._random_rng)
        weights=torch.ones((bad.shape[0],708),device=bad.device,dtype=torch.float32)
        weights[:,:512] = damaged if self.last_gate=='a' else 1.
        weights[:,512:] = damaged if self.last_gate=='v' else 1.
        self._weights=weights.detach()
        expected=.5+.5*(bad.shape[1]//2)/bad.shape[1]
        assert torch.allclose(damaged.mean(1),torch.full_like(damaged.mean(1),expected))
        self.last.update(token_score_mean=float(scores.mean()),token_score_std=float(scores.std(unbiased=False)),
            token_within_sample_std=float(scores.std(1,unbiased=False).mean()),damaged_weight_mean=float(damaged.mean()),
            damaged_weight_min=float(damaged.min()),damaged_weight_max=float(damaged.max()),
            extra_encoder_calls=weak_calls,token_signal=self.policy['signal'],token_mode=self.policy['mode'],
            token_allocation=self.policy['allocation'])

    def loss_calculation(self,test_input,eps=1e-7):
        self._raw_tokens=None;self._current_input=test_input;self._weights=None;self._weighted_joint=False
        self.last_gate=None
        try:return super().loss_calculation(test_input,eps)
        finally:self._current_input=None;self._raw_tokens=None


def settings_and_model(seed,variant):
    settings=evaluation.cfg.clone();settings.merge_from_file(str(evaluation.original.CONFIG));settings.TEST.NUM_WORKERS=4;settings.freeze()
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    torch.backends.cudnn.benchmark=settings.CUDNN.BENCHMARK
    backbone=base.dynamics.get_model(settings,50,'cuda')
    if variant=='baseline':
        model=base.dynamics.DASP(settings,backbone,50)
        model.last={};model.last_gate=None
        def observe(a,v,redundancy,update):
            ra,rv=redundancy;model.last_gate=('a' if ra>rv else 'v') if update else None
            model.last={'r_audio':ra,'r_video':rv,'routed':update,'updated':update,'optimizer_stepped':False}
        model.observe_batch=observe
        def record(optimizer,args,kwargs):model.last['optimizer_stepped']=True
        model.optimizer.register_step_post_hook(record)
    else:model=TokenDASP(settings,backbone,VARIANTS[variant])
    return settings,model.cuda().eval()


def loader_for(settings,phase,seed,spec):
    ids=set(evaluation.original.video_split()[phase])
    loader=evaluation.get_test_loader(setting='reset_each_shift',adaptation='dasp',dataset_name='ks50',
        data_root_dir=settings.DATA_DIR,domain_name=spec['domain'],domain_names_all=[spec['domain']],severity=spec['severity'],
        num_examples=-1,rng_seed=seed,batch_size=64,workers=4)
    loader.dataset.samples=[s for s in loader.dataset.samples if s['video_id'] in ids]
    assert len(loader.dataset.samples)==len(ids)
    return loader


def summarize(rows,segment='all'):
    values={k:r['segments'][segment]['accuracy'] for k,r in rows.items()}
    def average(keys):
        x=[values[k] for k in keys if values[k] is not None]
        return float(np.mean(x)) if x else None
    return {'corrupt_mean':average(k for k in values if k!='clean'),
            'video_mean':average(k for k in values if k.startswith('video')),
            'audio_mean':average(k for k in values if k.startswith('audio')),'clean':values['clean']}


def evaluate(phase,seed,variant,directory,suite):
    run=Path(directory).resolve();root=run.parent if suite=='reserved' else run
    protocol=json.loads((root/'protocol.json').read_text())
    assert protocol['hashes']['experiments/ks50_tokens.py']==evaluation.digest(__file__)
    if phase=='holdout':
        selection=json.loads((root/'selection.json').read_text())
        allowed=selection['diagnostic_variants'] if suite=='original' and seed==1 else selection['confirmation_variants']
        assert variant in allowed
        if suite=='reserved':assert selection['selected']
    settings,model=settings_and_model(seed,variant)
    initial={n:p.clone() for n,p in model.model.state_dict().items() if 'adapter' in n}
    out=run/f'{phase}-{seed}-{variant}.json';assert not out.exists();rows={}
    for key,spec in SUITES[suite].items():
        model.reset();assert all(torch.equal(model.model.state_dict()[n],p) for n,p in initial.items())
        loader=loader_for(settings,phase,seed,spec)
        ids=[s['video_id'] for s in loader.dataset.samples];predictions=[];labels=[];batches=[]
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
        for a,v,y in loader:
            # Labels never enter the model. DASP returns this batch's pre-update outputs.
            logits=model((a.cuda(),v.cuda()));assert torch.isfinite(logits).all()
            predictions.extend(logits.argmax(1).cpu().tolist());labels.extend(y.tolist())
            batches.append({**model.last,'n':len(y),'gate':model.last_gate})
        torch.cuda.synchronize()
        assert len(ids)==len(labels)==len(predictions)==len(set(ids))
        if key=='clean':assert all(torch.equal(model.model.state_dict()[n],p) for n,p in initial.items())
        correct=[int(p==y) for p,y in zip(predictions,labels)];segments={}
        for name,values in [('all',correct),('first8',correct[:512]),('later',correct[512:])]:
            segments[name]={'n':len(values),'correct':sum(values),'accuracy':sum(values)/len(values) if values else None}
        rows[key]={'n':len(ids),'correct':sum(correct),'ids':ids,'labels':labels,'predictions':predictions,
            'segments':segments,'batches':batches,'seconds':time.perf_counter()-start,
            'peak_MiB':torch.cuda.max_memory_allocated()/2**20,**spec}
        result={'phase':phase,'suite':suite,'seed':seed,'variant':variant,'policy':VARIANTS[variant],
            'method_sha256':evaluation.digest(__file__),'trainable_params':model.num_trainable_params,'rows':rows,
            'gradient_audits':getattr(model,'gradient_audits',[])}
        evaluation.write_json(out.with_suffix('.partial.json'),result)
        print('RESULT '+json.dumps({'condition':key,'correct':sum(correct),'n':len(ids)}),flush=True)
    if isinstance(model,TokenDASP):
        used={b['gate'] for r in rows.values() for b in r['batches'] if b['updated']}
        assert {a['gate'] for a in model.gradient_audits}==used
    result.update(complete=True,summary=summarize(rows),segments={s:summarize(rows,s) for s in ['first8','later']})
    evaluation.write_json(out,result);out.with_suffix('.partial.json').unlink()
    print('COMPLETE '+json.dumps(result['summary']),flush=True)
    del model;gc.collect();torch.cuda.empty_cache()
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['dev','holdout'],required=True);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--suite',choices=SUITES,default='original')
    p.add_argument('--run-dir',type=Path,required=True);args=p.parse_args()
    os.chdir(ROOT);torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    logging.getLogger('datasets.AudiosetDataset').addHandler(evaluation.RejectMediaFallback())
    evaluate(args.phase,args.seed,args.variant,args.run_dir,args.suite)
