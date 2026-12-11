"""Protect reliable queries inside joint fusion, without changing backbone weights."""
import argparse
import json
import logging
import math
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F
import ks50_mechanisms as base

ROOT=base.ROOT
evaluation=base.evaluation
NOVEL_CONDITIONS=base.NOVEL_CONDITIONS
VARIANTS={
    'baseline':{'kind':'baseline','plastic_lr_mult':1.,'attention':'off'},
    'control':{'kind':'baseline','plastic_lr_mult':1.,'attention':'off'},
    'plastic_lr4':{'kind':'baseline','plastic_lr_mult':4.,'attention':'off'},
    'source_plain':{'kind':'baseline','plastic_lr_mult':1.,'attention':'off','no_update':True},
    'source_directed':{'kind':'baseline','plastic_lr_mult':1.,'attention':'directed','no_update':True},
    'directed_lr1':{'kind':'baseline','plastic_lr_mult':1.,'attention':'directed'},
    'directed_lr4':{'kind':'baseline','plastic_lr_mult':4.,'attention':'directed'},
    'soft_directed_lr4':{'kind':'baseline','plastic_lr_mult':4.,'attention':'soft'},
    'bidirectional_lr4':{'kind':'baseline','plastic_lr_mult':4.,'attention':'bidirectional'},
}
CANDIDATES=['directed_lr1','directed_lr4','soft_directed_lr4']


class DirectedFusionDASP(base.MechanismDASP):
    def __init__(self,settings,model,policy):
        super().__init__(settings,model,policy)
        for block in self.model.module.blocks_u:
            attention=block.attn
            original=attention.forward
            def protected(x,return_attn=False,_attention=attention,_original=original):
                mode=self.policy['attention'];gate=self.last_gate
                if mode=='off' or gate is None or x.shape[1]!=708:
                    return _original(x,return_attn)
                batch,n,channels=x.shape
                qkv=_attention.qkv(x).reshape(batch,n,3,_attention.num_heads,_attention.head_dim).permute(2,0,3,1,4)
                q,k,v=qkv.unbind(0);q,k=_attention.q_norm(q),_attention.k_norm(k)
                bias=torch.zeros((n,n),device=x.device,dtype=q.dtype)
                damaged=slice(0,512) if gate=='a' else slice(512,708)
                reliable=slice(512,708) if gate=='a' else slice(0,512)
                factor=0.0
                if mode=='soft':
                    bad=self.last['r_audio' if gate=='a' else 'r_video']
                    good=self.last['r_video' if gate=='a' else 'r_audio']
                    factor=max(1e-4,min(1.0,good/max(bad,1e-7)))
                penalty=math.log(factor) if factor else float('-inf')
                # Rows are queries; healthy queries cannot read damaged values.
                bias[reliable,damaged]=penalty
                if mode=='bidirectional':bias[damaged,reliable]=penalty
                self.last['attention_cross_factor']=factor
                if _attention.fused_attn and not return_attn:
                    output=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,
                        dropout_p=_attention.attn_drop.p if _attention.training else 0.)
                    weights=None
                else:
                    weights=((q*_attention.scale)@k.transpose(-2,-1)+bias).softmax(-1)
                    weights=_attention.attn_drop(weights);output=weights@v
                output=output.transpose(1,2).reshape(batch,n,channels)
                output=_attention.proj_drop(_attention.proj(output))
                return output,weights if return_attn else None
            attention.forward=protected

    def loss_calculation(self,test_input,eps=1e-7):
        self.last_gate=None
        outputs,loss,update=super().loss_calculation(test_input,eps)
        if self.policy.get('no_update'):
            update=False;self.last['updated']=False
        return outputs,loss,update


def settings_and_model(seed,variant):
    settings=evaluation.cfg.clone();settings.merge_from_file(str(evaluation.original.CONFIG));settings.TEST.NUM_WORKERS=4;settings.freeze()
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    torch.backends.cudnn.benchmark=settings.CUDNN.BENCHMARK
    backbone=base.dynamics.get_model(settings,50,'cuda')
    model=base.dynamics.DASP(settings,backbone,50) if variant=='baseline' else DirectedFusionDASP(settings,backbone,VARIANTS[variant])
    return settings,model.cuda().eval()


def evaluate(phase,seed,variant,directory,suite='original'):
    run=Path(directory).resolve()
    if phase!='dev':
        selection=json.loads((run/'selection.json').read_text())
        assert selection['intervention_sha256']==evaluation.digest(__file__)
    base.VARIANTS=VARIANTS;base.settings_and_model=settings_and_model
    result=base.evaluate(phase,seed,variant,run,suite)
    result['intervention_sha256']=evaluation.digest(__file__)
    evaluation.write_json(run/f'{phase}-{seed}-{variant}.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['dev','holdout','full'],required=True);p.add_argument('--suite',choices=['original','novel'],default='original')
    p.add_argument('--seed',type=int,default=1);p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--run-dir',type=Path,required=True)
    args=p.parse_args();os.chdir(ROOT);torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');logging.getLogger('datasets.AudiosetDataset').addHandler(evaluation.RejectMediaFallback())
    evaluate(args.phase,args.seed,args.variant,args.run_dir,args.suite)
