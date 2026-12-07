"""P2 development-only reranking; labels never enter model adaptation."""
import json
from pathlib import Path
import sys
import torch
import ks50_next as trial
from dasp_next import candidate_mask


def main(directory):
    trial.setup();run=Path(directory)
    cfg,model=trial.make_model(1,'plastic_lr4')
    rows={};random=torch.Generator(device='cuda').manual_seed(20261206)
    for key in trial.CONDITIONS:
        if key=='clean':continue
        model.reset();loader,order=trial.make_loader(cfg,key)
        counts={m:{'correct':0,'rescued':0,'damaged':0,'covered':0,'candidate_sum':0} for m in ('top5','nucleus','random')}
        original=0;predictions=[]
        for audio,video,labels in loader:
            out=model((audio.cuda(),video.cuda()));target=labels.cuda()
            joint=out.argmax(1);right=joint.eq(target);original+=int(right.sum())
            predictions.extend(joint.cpu().tolist())
            tokens=model._source_cache[2 if model.last_gate=='a' else 1]
            with torch.no_grad(),torch.amp.autocast('cuda'):
                q=model.model.module.forward_decoder(tokens).float().softmax(1)
            for mode,row in counts.items():
                mask=candidate_mask(q,mode,random)
                modified=out.float().masked_fill(~mask,-torch.inf).argmax(1).eq(target)
                row['correct']+=int(modified.sum())
                row['rescued']+=int((modified&~right).sum())
                row['damaged']+=int((~modified&right).sum())
                row['covered']+=int(mask.gather(1,target[:,None]).sum())
                row['candidate_sum']+=int(mask.sum())
        rows[key]={'n':len(order),'ids':order,'original_correct':original,'original_predictions':predictions,'reranking':counts}
        print('RERANK '+json.dumps({'condition':key,'n':len(order),'original':original,'methods':counts}),flush=True)
    trial.evaluation.write_json(run/'candidate-reranking.json',{'complete':True,'label_usage':'Scoring only',
        'method':'plastic_lr4','rows':rows,'script_sha256':trial.evaluation.digest(__file__)})


if __name__=='__main__':main(sys.argv[1])
