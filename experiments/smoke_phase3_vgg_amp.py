"""Reproduce AMP overflow and check a fixed lower initial scale on real batches."""
import gc
import json
from pathlib import Path
import sys
import torch
import evaluate_phase3 as evaluator
import phase3_data as data
from phase3_amp_entry import POLICY, install


def main(directory):
    run=Path(directory).resolve();data.setup();out=run/'vgg-amp-smoke.json'
    assert not out.exists()
    evaluator.VARIANTS['plastic_modality_lr']={'plastic_lr':1,'plastic_lrs':{'a':1,'v':4}}
    keys=['audio_gaussian_noise','dual_gaussian_noise_gaussian_noise','video_glass_blur']
    inputs={}
    for key in keys:
        loader,ids=data.loader('vggsound',data.CONDITIONS[key],5,'dev',1)
        batches=[]
        for batch in loader:
            batches.append(batch)
            if len(batches)==2:break
        inputs[key]=batches
    source=json.loads((run/'vggsound-vgg_transfer-1-source.json').read_text())
    records=[]
    names=['baseline','plastic_lr4','pta','dual_lr4','shift_reset_lr4','periodic_reset_lr4',
           'ln4_p3_modality_lr','plastic_modality_lr']
    installed=False
    for name,scale in [('baseline',65536),*[(name,4096) for name in names]]:
        if scale==4096 and not installed:
            install();installed=True
        _,model=evaluator.make_model('vggsound',1,name,run)
        assert model.scaler.get_scale()==scale
        steps=[0];nonfinite=[]
        def count(*_):steps[0]+=1
        hook=model.optimizer.register_step_post_hook(count)
        original_zero=model.optimizer.zero_grad
        def zero(*args,**kwargs):
            nonfinite.append([n for n,p in model.model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()])
            return original_zero(*args,**kwargs)
        model.optimizer.zero_grad=zero
        for key in keys if scale==4096 else keys[:1]:
            model.reset()
            for index,(audio,video,labels) in enumerate(inputs[key] if scale==4096 else inputs[key][:1]):
                before=steps[0];initial_scale=model.scaler.get_scale()
                with torch.no_grad():logits=model((audio.cuda(),video.cuda()))
                assert torch.isfinite(logits).all()
                predicted=logits.argmax(1).cpu().tolist()
                record={'variant':name,'initial_scale':scale,'condition':key,'batch':index,
                    'optimizer_steps':steps[0]-before,'scale_before':initial_scale,'scale_after':model.scaler.get_scale(),
                    'expected_optimizer_steps':model.last.get('expected_optimizer_steps',0),
                    'gate':model.last.get('gate'),'quadrant':model.last.get('quadrant'),
                    'nonfinite_gradient_names':nonfinite[-1],
                    'first_prediction_mismatches':sum(p!=q for p,q in zip(predicted,source['rows'][key]['predictions'][:len(predicted)])) if index==0 else None}
                records.append(record);data.write_json(run/'vgg-amp-smoke.partial.json',records)
                if scale==65536:
                    assert record['optimizer_steps']==0 and record['scale_after']<initial_scale and record['nonfinite_gradient_names']
                else:
                    assert record['optimizer_steps']==record['expected_optimizer_steps'] and record['scale_after']==4096 and not record['nonfinite_gradient_names'],record
                    if index==0:assert record['first_prediction_mismatches']==0,record
                    assert all(torch.isfinite(p).all() for p in model.model.parameters() if p.requires_grad)
                print(json.dumps(record),flush=True)
        hook.remove();model.optimizer.zero_grad=original_zero
        del model,original_zero;gc.collect();torch.cuda.empty_cache()
    data.write_json(out,{'complete':True,'policy':POLICY,'records':records,
        'wrapper_sha256':data.digest(Path(__file__).with_name('phase3_amp_entry.py')),'script_sha256':data.digest(__file__)})
    (run/'vgg-amp-smoke.partial.json').unlink()


if __name__=='__main__':main(sys.argv[1])
