"""Generate only held-out, unused corruption type/severity pairs, deterministically."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'experiments'))


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,payload):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(payload,indent=2)+'\n');temporary.replace(path)


def generate(task):
    import numpy as np
    from PIL import Image
    from torchvision import transforms as T
    import soundfile as sf
    source,target,kind,video_id=task;source=Path(source);target=Path(target)
    assert target.resolve().is_relative_to(ROOT/'data/Kinetics50') and source!=target
    assert not target.exists(),'Reserved target already exists; provenance must be checked before reuse'
    target.parent.mkdir(parents=True,exist_ok=True)
    assert shutil.disk_usage(target.parent).free>1024**3
    seed=int.from_bytes(hashlib.sha256(('DASP-token-reserved-20261204/'+kind+'/'+video_id).encode()).digest()[:4],'big')
    np.random.seed(seed);temporary=target.with_name(target.stem+'.generating'+target.suffix)
    if kind=='video_shot_s5':
        from preprocess.make_corruptions_image import shot_noise
        with Image.open(source) as original:
            x=T.Compose([T.Resize(256),T.CenterCrop(224)])(original.convert('RGB'))
            y=shot_noise(x,5)
            (y if isinstance(y,Image.Image) else Image.fromarray(np.uint8(y))).save(temporary,quality=85,optimize=True)
        with Image.open(temporary) as im:assert im.size==(224,224);im.verify()
    else:
        from preprocess.make_corruptions_audio import apply_gaussian_noise
        apply_gaussian_noise(str(source),str(temporary),3)
        info=sf.info(temporary);assert info.frames>0 and info.channels==1 and info.samplerate==16000
    temporary.replace(target)
    return {'video_id':video_id,'condition':kind,'seed':seed,'source':str(source.relative_to(ROOT)),
            'source_sha256':sha(source),'path':str(target.relative_to(ROOT)),'sha256':sha(target),'bytes':target.stat().st_size}


def main(directory):
    os.chdir(ROOT)
    from ks50_single import video_split
    run=Path(directory).resolve();run.mkdir(parents=True,exist_ok=True)
    ids=set(video_split()['holdout']);samples=json.loads((ROOT/'datasets/ks50_list/test_list.json').read_text())['data']
    data=ROOT/'data/Kinetics50';tasks=[]
    for s in samples:
        if s['video_id'] not in ids:continue
        folder,name=s['wav'].split('/')
        tasks.append((str(data/s['wav']),str(data/(folder+'-C')/'gaussian_noise/severity_3'/name),'audio_gaussian_s3',s['video_id']))
        folder=s['video_path'].split('/')[0]
        tasks.append((str(data/s['video_path']/'frame_5'/(s['video_id']+'.jpg')),
                      str(data/(folder+'-C')/'shot_noise/severity_5/frame_5'/(s['video_id']+'.jpg')),'video_shot_s5',s['video_id']))
    assert len(tasks)==3936 and all(Path(t[0]).is_file() and not Path(t[1]).exists() for t in tasks)
    state={'state':'running','expected':len(tasks),'completed':0,'started_utc':datetime.now(timezone.utc).isoformat()}
    write(run/'data-status.json',state);start=time.perf_counter();rows=[]
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(generate,t) for t in tasks]
            for f in as_completed(futures):
                rows.append(f.result());state['completed']=len(rows)
                if len(rows)%100==0:write(run/'data-status.json',state)
        paths=['experiments/prepare_ks50_token_reserved.py','preprocess/make_corruptions_audio.py',
               'preprocess/make_corruptions_image.py','datasets/ks50_list/test_list.json']
        write(run/'data-manifest.json',{'video_ids':sorted(ids),'conditions':['video_shot_s5','audio_gaussian_s3'],
             'input_hashes':{p:sha(ROOT/p) for p in paths},'files':sorted(rows,key=lambda r:(r['condition'],r['video_id']))})
        state.update(state='complete',seconds=time.perf_counter()-start,bytes=sum(r['bytes'] for r in rows),manifest_sha256=sha(run/'data-manifest.json'))
        write(run/'data-status.json',state);print(json.dumps(state),flush=True)
    except BaseException:
        state.update(state='failed',error=traceback.format_exc());write(run/'data-status.json',state);raise


if __name__=='__main__':main(sys.argv[1])
