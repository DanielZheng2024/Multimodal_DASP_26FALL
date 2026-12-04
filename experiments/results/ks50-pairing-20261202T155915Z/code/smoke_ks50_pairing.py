"""Check real-input initialization, gradient paths, and reset before freezing trials."""
import gc
import json
import os
from pathlib import Path
import sys
import torch
import ks50_pairing as trial


def main(directory):
    os.chdir(trial.ROOT);torch.set_num_threads(4)
    run=Path(directory).resolve()
    settings=trial.evaluation.cfg.clone();settings.merge_from_file(str(trial.evaluation.original.CONFIG))
    ids=set(trial.evaluation.original.video_split()['dev'])
    inputs={}
    for key in ('video_gaussian','audio_gaussian','clean'):
        condition=trial.evaluation.original.CONDITIONS[key]
        loader=trial.evaluation.get_test_loader(setting='reset_each_shift',adaptation='dasp',dataset_name='ks50',
            data_root_dir=settings.DATA_DIR,domain_name=condition,domain_names_all=[condition],severity=5 if condition else 0,
            num_examples=-1,rng_seed=1,batch_size=64,workers=2)
        loader.dataset.samples=[s for s in loader.dataset.samples if s['video_id'] in ids]
        a,v,_=next(iter(loader));inputs[key]=(a,v)
    reference={};records={}
    names=['baseline','control','plastic_lr4','context_self_lr4','context_cross_lr4','paired_03_lr4','paired_context_lr4']
    for name in names:
        _,model=trial.settings_and_model(1,name)
        records[name]={}
        initial={k:v.clone() for k,v in model.model.state_dict().items() if 'adapter' in k}
        for key,values in inputs.items():
            model.reset();x=tuple(t.cuda() for t in values)
            output=model(x);assert torch.isfinite(output).all()
            predictions=output.argmax(1).cpu()
            if name=='baseline':reference[key]=predictions
            assert torch.equal(predictions,reference[key]),f'Nonidentity initialization {name}/{key}'
            detail=dict(getattr(model,'last',{}));detail.pop('joint_entropy',None)
            records[name][key]={'initial_predictions_match':True,**detail}
            if trial.VARIANTS[name].get('anchor') or key=='clean':
                for k,v in initial.items():
                    if key=='clean' or k.startswith('internal_adapter_'):assert torch.equal(model.model.state_dict()[k],v)
            model.reset();assert all(torch.equal(model.model.state_dict()[k],v) for k,v in initial.items())
        print('SMOKE '+json.dumps({'variant':name,'records':records[name]}),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    trial.evaluation.write_json(run/'smoke.json',{'complete':True,'method_sha256':trial.evaluation.digest(trial.__file__),'records':records})


if __name__=='__main__':main(sys.argv[1])
