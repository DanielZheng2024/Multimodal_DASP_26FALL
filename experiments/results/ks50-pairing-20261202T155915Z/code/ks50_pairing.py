"""Follow-up: full-strength conditional inputs and within-video alignment."""
import argparse
import logging
import os
from pathlib import Path
import random
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import ks50_mechanisms as base

evaluation=base.evaluation
ROOT=base.ROOT
NOVEL_CONDITIONS=base.NOVEL_CONDITIONS
VARIANTS={
    'baseline':{'kind':'baseline','family':'reference','plastic_lr_mult':1.0},
    'control':{'kind':'baseline','family':'reference','plastic_lr_mult':1.0},
    'plastic_lr4':{'kind':'baseline','family':'reference','plastic_lr_mult':4.0},
    'context_self_lr4':{'kind':'conditioned','family':'context','plastic_lr_mult':4.0,'conditioned_input':'self'},
    'context_cross_lr4':{'kind':'conditioned','family':'context','plastic_lr_mult':4.0,'conditioned_input':'cross'},
    'paired_01_lr4':{'kind':'paired','family':'paired','plastic_lr_mult':4.0,'pair_weight':0.1},
    'paired_03_lr4':{'kind':'paired','family':'paired','plastic_lr_mult':4.0,'pair_weight':0.3},
    'paired_context_lr4':{'kind':'paired','family':'paired','plastic_lr_mult':4.0,'pair_weight':0.1,'conditioned_input':'cross'},
}


class ConditionedPlastic(nn.Module):
    def __init__(self,linear):
        super().__init__();self.linear=linear;self.context=None

    def forward(self,tokens):
        assert self.context is not None and len(self.context)==len(tokens)
        # Preserve each sample's input Frobenius norm; all scales are unlabeled.
        with torch.amp.autocast('cuda',enabled=False):
            x=tokens.float();c=self.context.detach().float().unsqueeze(1)
            c=c*(x.detach().square().mean((1,2),keepdim=True).sqrt()/c.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-6))
            mixed=x+c
            mixed=mixed*(x.detach().norm(dim=(1,2),keepdim=True)/mixed.detach().norm(dim=(1,2),keepdim=True).clamp_min(1e-6))
        return self.linear(mixed)


class PairingDASP(base.MechanismDASP):
    def configure_model(self):
        super().configure_model()
        if self.policy.get('conditioned_input'):
            for side in ('a','v'):
                setattr(self.model,'external_adapter_'+side,ConditionedPlastic(getattr(self.model,'external_adapter_'+side)))

    def __init__(self,settings,model,policy):
        super().__init__(settings,model,policy)
        if policy.get('conditioned_input'):
            encode=self.model.module.forward_encoder
            def capture(a,v):
                a,v=encode(a,v)
                ca,cv=(v,a) if policy['conditioned_input']=='cross' else (a,v)
                self.model.external_adapter_a.context=F.layer_norm(ca.detach().float().mean(1),(768,))
                self.model.external_adapter_v.context=F.layer_norm(cv.detach().float().mean(1),(768,))
                return a,v
            self.model.module.forward_encoder=capture
        self.teacher_features=None
        if policy.get('pair_weight'):
            forward=self.model.module.forward
            def capture_features(*args,**kwargs):
                result=forward(*args,**kwargs)
                self.teacher_features=(result[3].detach(),result[4].detach())
                return result
            self.model.module.forward=capture_features

    def reset(self):
        super().reset();self.teacher_features=None
        if self.policy.get('conditioned_input'):
            self.model.external_adapter_a.context=None;self.model.external_adapter_v.context=None

    def loss_calculation(self,test_input,eps=1e-7):
        outputs,loss,update=super().loss_calculation(test_input,eps)
        if update and self.policy.get('pair_weight'):
            # Last decoder record is the adapted joint input; no second encoder pass.
            joint=self.decoder_records[-1][0]
            x=joint[:,:512] if self.last_gate=='a' else joint[:,512:]
            for block in self.model.module.blocks_u:x=block(x)
            student=self.model.module.norm(x).float().mean(1)
            teacher=self.teacher_features[1 if self.last_gate=='a' else 0].float()
            with torch.amp.autocast('cuda',enabled=False):
                student=F.normalize(student-student.mean(0,keepdim=True),dim=1,eps=1e-6)
                teacher=F.normalize(teacher-teacher.mean(0,keepdim=True),dim=1,eps=1e-6)
                scores=student@teacher.T/0.1
                paired_indices=torch.arange(len(student),device=student.device)
                pairing=.5*(F.cross_entropy(scores,paired_indices)+F.cross_entropy(scores.T,paired_indices))
            loss=loss+self.policy['pair_weight']*pairing
            self.last.update(pair_loss=float(pairing.detach()),paired_retrieval_top1=float((scores.detach().argmax(1)==paired_indices).float().mean()))
        assert torch.isfinite(loss)
        return outputs,loss,update


def settings_and_model(seed,variant):
    settings=evaluation.cfg.clone();settings.merge_from_file(str(evaluation.original.CONFIG));settings.TEST.NUM_WORKERS=4;settings.freeze()
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
    torch.backends.cudnn.benchmark=settings.CUDNN.BENCHMARK
    backbone=base.dynamics.get_model(settings,50,'cuda')
    model=base.dynamics.DASP(settings,backbone,50) if variant=='baseline' else PairingDASP(settings,backbone,VARIANTS[variant])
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
    p.add_argument('--phase',choices=['dev','holdout','full'],required=True)
    p.add_argument('--suite',choices=['original','novel'],default='original');p.add_argument('--seed',type=int,default=1)
    p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--run-dir',type=Path,required=True)
    args=p.parse_args();os.chdir(ROOT);torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    logging.getLogger('datasets.AudiosetDataset').addHandler(evaluation.RejectMediaFallback())
    evaluate(args.phase,args.seed,args.variant,args.run_dir,args.suite)
