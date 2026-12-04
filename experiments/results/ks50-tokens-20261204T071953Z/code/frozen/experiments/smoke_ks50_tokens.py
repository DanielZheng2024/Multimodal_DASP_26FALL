"""Real-batch checks for routing, controls, clean preservation and prediction order."""
import gc
import json
import os
from pathlib import Path
import sys
import torch
import ks50_tokens as trial


def main(directory):
    os.chdir(trial.ROOT);torch.set_num_threads(4)
    settings=trial.evaluation.cfg.clone();settings.merge_from_file(str(trial.evaluation.original.CONFIG))
    inputs={}
    for key in ['video_gaussian','audio_gaussian','clean']:
        loader=trial.loader_for(settings,'dev',1,trial.SUITES['original'][key])
        a,v,_=next(iter(loader));inputs[key]=(a.cuda(),v.cuda())
    generator=torch.Generator(device='cuda').manual_seed(99)
    state=torch.cuda.get_rng_state()
    for tokens in [196,512]:
        scores=torch.arange(tokens,device='cuda').float().repeat(4,1)
        for allocation in ['rank','random','uniform']:
            w=trial.allocate_weights(scores,allocation,generator)
            assert torch.equal(w.mean(1),torch.full((4,),.75,device='cuda')) and not w.requires_grad
    assert torch.equal(state,torch.cuda.get_rng_state()),'Control consumed the default GPU RNG'
    variants=['baseline','control','plastic_lr4','support_pool','support_attention','support_both',
              'support_both_random','support_both_uniform','stability_pool','stability_attention',
              'stability_both','stability_both_random','stability_both_uniform']
    references={};records={}
    for name in variants:
        _,model=trial.settings_and_model(1,name);records[name]={}
        initial={k:v.clone() for k,v in model.model.state_dict().items() if 'adapter' in k}
        assert model.num_trainable_params==1277952
        for key,data in inputs.items():
            model.reset()
            with torch.no_grad(),torch.amp.autocast('cuda'):
                before=model.loss_calculation(data)[0].detach()
            model.reset();actual=model(data)
            assert torch.isfinite(actual).all() and torch.equal(before.argmax(1),actual.argmax(1)),(name,key,'pre-update mismatch')
            if name=='baseline':references[key]=actual.argmax(1).cpu()
            if name=='control' or key=='clean':assert torch.equal(actual.argmax(1).cpu(),references[key])
            row={k:v for k,v in model.last.items() if k!='joint_entropy'}
            row['prediction_before_update_verified']=True
            if key=='clean':
                assert not row['optimizer_stepped'] and all(torch.equal(model.model.state_dict()[k],v) for k,v in initial.items())
                if isinstance(model,trial.TokenDASP):assert model._weights is None
            else:
                assert row['optimizer_stepped']
                if name.startswith(('support','stability')):
                    assert not model._weights.requires_grad
                    healthy=model._weights[:,512:] if model.last_gate=='a' else model._weights[:,:512]
                    assert torch.equal(healthy,torch.ones_like(healthy))
                    assert row['extra_encoder_calls']==int(name.startswith('stability'))
            # Reset must also rewind private noise/permutation streams.
            model.reset();repeated=model(data)
            assert torch.equal(repeated.argmax(1),actual.argmax(1)),(name,key,'reset mismatch')
            model.reset();assert all(torch.equal(model.model.state_dict()[k],v) for k,v in initial.items())
            records[name][key]=row
        print('SMOKE '+json.dumps({'variant':name,'records':records[name]}),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    trial.evaluation.write_json(Path(directory)/'smoke.json',{'complete':True,'method_sha256':trial.evaluation.digest(trial.__file__),'records':records})


if __name__=='__main__':main(sys.argv[1])
