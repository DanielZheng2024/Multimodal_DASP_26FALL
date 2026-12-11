"""Check mask routing, no-update controls, and reliable-token isolation."""
import gc
import json
import os
from pathlib import Path
import sys
import torch
import ks50_directed_fusion as trial


def main(directory):
    os.chdir(trial.ROOT);torch.set_num_threads(4)
    settings=trial.evaluation.cfg.clone();settings.merge_from_file(str(trial.evaluation.original.CONFIG))
    ids=set(trial.evaluation.original.video_split()['dev']);inputs={}
    for key in ['video_gaussian','audio_gaussian','clean']:
        c=trial.evaluation.original.CONDITIONS[key]
        loader=trial.evaluation.get_test_loader(setting='reset_each_shift',adaptation='dasp',dataset_name='ks50',data_root_dir=settings.DATA_DIR,
            domain_name=c,domain_names_all=[c],severity=5 if c else 0,num_examples=-1,rng_seed=1,batch_size=64,workers=2)
        loader.dataset.samples=[s for s in loader.dataset.samples if s['video_id'] in ids]
        a,v,_=next(iter(loader));inputs[key]=(a,v)
    reference={};records={}
    for name in ['baseline','control','source_plain','source_directed','directed_lr4','soft_directed_lr4','bidirectional_lr4']:
        _,model=trial.settings_and_model(1,name);records[name]={}
        initial={k:v.clone() for k,v in model.model.state_dict().items() if 'adapter' in k}
        for key,data in inputs.items():
            model.reset();output=model(tuple(t.cuda() for t in data));assert torch.isfinite(output).all()
            prediction=output.argmax(1).cpu()
            if name=='baseline':reference[key]=prediction
            if key=='clean' or name in ['control','source_plain']:assert torch.equal(prediction,reference[key])
            detail=dict(getattr(model,'last',{}));detail.pop('joint_entropy',None)
            if name!='baseline' and key!='clean' and trial.VARIANTS[name]['attention'] in ['directed','bidirectional']:
                joint=model.decoder_records[-1][0].detach()
                clean=joint[:,512:] if model.last_gate=='a' else joint[:,:512]
                with torch.no_grad(),torch.amp.autocast('cuda'):
                    whole=joint;single=clean
                    for block in model.model.module.blocks_u:whole=block(whole);single=block(single)
                    reliable=whole[:,512:] if model.last_gate=='a' else whole[:,:512]
                relative=float((reliable.float()-single.float()).norm()/single.float().norm())
                assert relative<0.005,f'Clean-token shielding failed: {relative}'
                detail['reliable_token_relative_error']=relative
            if key=='clean' or trial.VARIANTS[name].get('no_update'):
                assert all(torch.equal(model.model.state_dict()[k],v) for k,v in initial.items())
            model.reset();assert all(torch.equal(model.model.state_dict()[k],v) for k,v in initial.items())
            records[name][key]=detail
        print('SMOKE '+json.dumps({'variant':name,'records':records[name]}),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    trial.evaluation.write_json(Path(directory)/'smoke.json',{'complete':True,'intervention_sha256':trial.evaluation.digest(trial.__file__),'records':records})


if __name__=='__main__':main(sys.argv[1])
