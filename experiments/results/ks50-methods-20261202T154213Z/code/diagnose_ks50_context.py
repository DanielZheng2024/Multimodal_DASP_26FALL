"""Unlabeled first-batch context amplitude and paired-feature diagnostics."""
import json
import os
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
import ks50_mechanisms as trial


def embedding(model,tokens):
    for block in model.module.blocks_u:tokens=block(tokens)
    return model.module.norm(tokens).float().mean(1)


def main(directory):
    os.chdir(trial.ROOT);torch.set_num_threads(4)
    records={}
    for name in ['context_cross_lr4','context_self_lr4']:
        settings,model=trial.settings_and_model(1,name)
        records[name]={}
        for key in ['video_gaussian','audio_gaussian']:
            condition=trial.evaluation.original.CONDITIONS[key]
            model.reset()
            loader=trial.evaluation.get_test_loader(setting='reset_each_shift',adaptation='dasp',dataset_name='ks50',
                data_root_dir=settings.DATA_DIR,domain_name=condition,domain_names_all=[condition],severity=5,
                num_examples=-1,rng_seed=1,batch_size=64,workers=2)
            ids=set(trial.evaluation.original.video_split()['dev'])
            loader.dataset.samples=[s for s in loader.dataset.samples if s['video_id'] in ids]
            a,v,_=next(iter(loader));model((a.cuda(),v.cuda()))
            raw=model.decoder_records[0][0]
            side=model.last_gate
            damaged=raw[:,:512] if side=='a' else raw[:,512:]
            reliable=raw[:,512:] if side=='a' else raw[:,:512]
            module=getattr(model.model,'external_adapter_'+side)
            with torch.no_grad(),torch.amp.autocast('cuda'):
                before=damaged+getattr(model.model,'internal_adapter_'+side)(damaged)
                linear=module.linear(before).float()
                context=module.up(F.relu(module.down(module.context))).float().unsqueeze(1).expand_as(linear)
                student=F.normalize(embedding(model.model,damaged),dim=1)
                teacher=F.normalize(embedding(model.model,reliable),dim=1)
            similarity=student.float()@teacher.float().T
            off=~torch.eye(len(student),device='cuda',dtype=torch.bool)
            records[name][key]={'context_to_linear_norm':float(context.norm()/linear.norm()),
                'context_to_raw_norm':float(context.norm()/damaged.float().norm()),
                'linear_to_raw_norm':float(linear.norm()/damaged.float().norm()),
                'matched_cosine':float(similarity.diag().mean()),'unmatched_cosine':float(similarity[off].mean()),
                'paired_retrieval_top1':float((similarity.argmax(1)==torch.arange(len(student),device='cuda')).float().mean())}
        del model;torch.cuda.empty_cache()
    result={'records':records,'scope':'First development batch per modality; no labels used or scored',
            'diagnostic_sha256':trial.evaluation.digest(__file__)}
    trial.evaluation.write_json(Path(directory)/'context-diagnosis.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main(sys.argv[1])
