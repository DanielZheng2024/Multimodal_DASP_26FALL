"""Original objective with modality-specific, unlabeled feature-step matched LR."""
import argparse
import json
import logging
import os
from pathlib import Path
import random
import numpy as np
import torch
import ks50_mechanisms as base


class StepControl(base.MechanismDASP):
    def setup_optimizer(self):
        groups={'a':[],'v':[],'stable':[]}
        for name,param in self.model.named_parameters():
            if param.requires_grad:
                side='a' if name.startswith('external_adapter_a') else 'v' if name.startswith('external_adapter_v') else 'stable'
                groups[side].append(param)
        assert sum(len(v) for v in groups.values())==len(self.params)
        return torch.optim.Adam([{'params':params,'lr':self.cfg.OPTIM.LR*self.policy['multipliers'].get(side,1.0)}
                                 for side,params in groups.items()],betas=(self.cfg.OPTIM.BETA,0.999),weight_decay=self.cfg.OPTIM.WD)


def main(args):
    os.chdir(base.ROOT);torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    logging.getLogger('datasets.AudiosetDataset').addHandler(base.evaluation.RejectMediaFallback())
    run=args.run_dir.resolve();parent=run.parent.parent
    registered=json.loads((parent/'step-control-preregistered.json').read_text())
    policy={'kind':'baseline','family':'step_control','plastic_lr_mult':1.0,'multipliers':registered['plastic_lr_multipliers']}
    def factory(seed,variant):
        settings=base.evaluation.cfg.clone();settings.merge_from_file(str(base.evaluation.original.CONFIG));settings.TEST.NUM_WORKERS=4;settings.freeze()
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed);random.seed(seed)
        torch.backends.cudnn.benchmark=settings.CUDNN.BENCHMARK
        backbone=base.dynamics.get_model(settings,50,'cuda')
        return settings,StepControl(settings,backbone,policy).cuda().eval()
    base.VARIANTS={'step_matched':policy};base.settings_and_model=factory
    result=base.evaluate('holdout',args.seed,'step_matched',run,args.suite)
    result['control_sha256']=base.evaluation.digest(__file__)
    base.evaluation.write_json(run/f'holdout-{args.seed}-step_matched.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--suite',choices=['original','novel'],required=True);p.add_argument('--run-dir',type=Path,required=True)
    main(p.parse_args())
