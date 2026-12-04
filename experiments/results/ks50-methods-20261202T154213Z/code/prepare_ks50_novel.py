"""Generate two reserved corruption conditions with the repository operators."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def generate(task):
    import numpy as np
    from PIL import Image
    from torchvision import transforms as T
    import soundfile as sf
    source,target,kind,video_id=map(str,task)
    source,target=Path(source),Path(target)
    assert source!=target and target.resolve().is_relative_to(ROOT/'data/Kinetics50')
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        assert shutil.disk_usage(target.parent).free>700*2**20,'Insufficient free disk'
        temporary=target.with_name(target.stem+'.generating'+target.suffix)
        if kind=='contrast':
            from preprocess.make_corruptions_image import contrast
            with Image.open(source) as original:
                transformed=T.Compose([T.Resize(256),T.CenterCrop(224)])(original.convert('RGB'))
                distorted=contrast(transformed,5)
                result=distorted if isinstance(distorted,Image.Image) else Image.fromarray(np.uint8(distorted))
                result.save(temporary,quality=85,optimize=True)
        else:
            from preprocess.make_corruptions_audio import apply_external_noise
            apply_external_noise(str(source),str(ROOT/'preprocess/noisy_audios/crowd.wav'),str(temporary),5)
        temporary.replace(target)
    if kind=='contrast':
        with Image.open(target) as im:assert im.size==(224,224);im.verify()
    else:
        info=sf.info(target)
        assert info.frames>0 and info.samplerate>0
    return {'video_id':video_id,'corruption':kind,'source':str(source.relative_to(ROOT)),
            'path':str(target.relative_to(ROOT)),'source_sha256':digest(source),'sha256':digest(target),'bytes':target.stat().st_size}


def main(directory):
    os.chdir(ROOT)
    run=Path(directory).resolve();run.mkdir(parents=True,exist_ok=True)
    samples=json.loads((ROOT/'datasets/ks50_list/test_list.json').read_text())['data']
    root=ROOT/'data/Kinetics50';tasks=[]
    for sample in samples:
        video=sample['video_id']
        folder=sample['video_path'].split('/')[0]
        tasks.append((root/sample['video_path']/'frame_5'/f'{video}.jpg',root/(folder+'-C')/'contrast/severity_5/frame_5'/f'{video}.jpg','contrast',video))
        folder,name=sample['wav'].split('/')
        tasks.append((root/sample['wav'],root/(folder+'-C')/'crowd/severity_5'/name,'crowd',video))
    assert len(tasks)==4932 and all(Path(t[0]).is_file() for t in tasks)
    status={'state':'running','started_utc':datetime.now(timezone.utc).isoformat(),'completed':0,'expected':len(tasks)}
    write(run/'data-status.json',status);started=time.perf_counter();rows=[]
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(generate,task) for task in tasks]
            for future in as_completed(futures):
                rows.append(future.result());status['completed']=len(rows)
                if len(rows)%100==0:write(run/'data-status.json',status)
        rows.sort(key=lambda r:(r['corruption'],r['video_id']))
        assert len({(r['corruption'],r['video_id']) for r in rows})==len(tasks)
        files=['experiments/prepare_ks50_novel.py','preprocess/make_corruptions_image.py',
               'preprocess/make_corruptions_audio.py','preprocess/noisy_audios/crowd.wav','datasets/ks50_list/test_list.json']
        write(run/'data-manifest.json',{'severity':5,'conditions':['video_contrast','audio_crowd'],
            'selection_role':'Reserved condition types; no accuracy used for development selection',
            'input_hashes':{name:digest(ROOT/name) for name in files},'files':rows})
        status.update(state='complete',seconds=time.perf_counter()-started,bytes=sum(r['bytes'] for r in rows),
                      manifest_sha256=digest(run/'data-manifest.json'),finished_utc=datetime.now(timezone.utc).isoformat())
        write(run/'data-status.json',status);print(json.dumps(status),flush=True)
    except Exception as error:
        status.update(state='failed',error=repr(error));write(run/'data-status.json',status);raise


if __name__=='__main__':main(sys.argv[1])
