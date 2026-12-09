"""Fixed splits and deterministic missing corruptions for dual/continual experiments."""
from collections import defaultdict
import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import soundfile as sf
import torch
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments'))
from conf import cfg
import datasets.corruption_datasets as factory
from datasets.AudiosetDataset import AudiosetDataset
from datasets.data_loading import get_test_loader
from ks50_adaptation import RejectMediaFallback, digest, write_json
from ks50_single import video_split

MEDIA_CACHE = ROOT / 'cache/phase3-media'
AUDIO = ('gaussian_noise', 'traffic', 'rain')
VIDEO = ('gaussian_noise', 'glass_blur', 'fog')
SINGLES = {**{'video_' + x: {'video': x} for x in VIDEO},
           **{'audio_' + x: {'audio': x} for x in AUDIO}}
DUALS = {'dual_' + a + '_' + v: {'audio': a, 'video': v} for a in AUDIO for v in VIDEO}
DIAGONAL = ['dual_' + a + '_' + v for a, v in zip(AUDIO, VIDEO)]
CONDITIONS = {'clean': {}, **SINGLES, **DUALS}


def media_seed(dataset, kind, method, severity, name):
    return int.from_bytes(hashlib.blake2s(
        f'{dataset}/{kind}/{method}/{severity}/{name}'.encode(), digest_size=4).digest(), 'little')


class LazyCorruptDataset(AudiosetDataset):
    def _wav2fbank(self, audio_path):
        p = Path(audio_path)
        if p.is_file():
            return super()._wav2fbank(audio_path)
        family = p.parents[2]
        if not family.name.endswith('-C') or not p.parent.name.startswith('severity_'):
            raise FileNotFoundError(p)
        method, severity = p.parents[1].name, int(p.parent.name.removeprefix('severity_'))
        raw = family.parent / family.name[:-2] / p.name
        dataset = 'ks50' if family.parent.name == 'Kinetics50' else 'vggsound'
        from preprocess.make_corruptions_audio import apply_external_noise
        with BytesIO() as output:
            if method == 'gaussian_noise':
                wave, rate = sf.read(raw)
                rng = np.random.RandomState(media_seed(dataset, 'audio', method, severity, p.name))
                noise = rng.normal(0, [.08, .12, .18, .26, .38][severity - 1], len(wave))
                if wave.ndim == 2:
                    noise = noise[:, None]
                sf.write(output, wave + noise, rate, format='WAV', subtype='PCM_16')
            else:
                apply_external_noise(str(raw), str(ROOT / 'preprocess/noisy_audios' / (method + '.wav')),
                                     output, severity)
            output.seek(0)
            return super()._wav2fbank(output)

    def rand_select_image(self, video_id, video_path):
        directory = Path(video_path)
        for frame in range(5, -1, -1):
            p = directory / f'frame_{frame}' / (video_id + '.jpg')
            if p.is_file():
                return str(p)
        if not directory.name.startswith('severity_') or not directory.parents[1].name.endswith('-C'):
            raise FileNotFoundError(directory / video_id)
        method = directory.parent.name
        severity = int(directory.name.removeprefix('severity_'))
        family = directory.parents[1]
        clean = family.parent / family.name[:-2]
        source = Path(super().rand_select_image(video_id, str(clean)))
        dataset = 'ks50' if family.parent.name == 'Kinetics50' else 'vggsound'
        target = MEDIA_CACHE / dataset / method / str(severity) / source.parent.name / source.name
        if not target.exists():
            from preprocess import make_corruptions_image as corrupt
            seed = media_seed(dataset, 'video', method, severity, source.name)
            np.random.seed(seed)
            picture = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])(corrupt.pil_loader(source))
            if method == 'glass_blur':
                sys.path.insert(0, '/workspace/DASP/prep')
                from fast_glass import glass_blur
                distorted = glass_blur(picture, severity)
            elif method == 'impulse_noise':
                # skimage uses an independent Generator; seed it explicitly.
                distorted = corrupt.skutil.random_noise(np.array(picture, dtype=np.float32) / 255.,
                    mode='s&p', amount=[.03, .06, .09, .17, .27][severity - 1], rng=np.random.default_rng(seed)) * 255
            else:
                distorted = corrupt.CORRUPTIONS[method](picture, severity)
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(target.stem + f'.{os.getpid()}.tmp.jpg')
            Image.fromarray(np.uint8(distorted)).save(temp, quality=85, optimize=True)
            temp.replace(target)
        return str(target)


def setup():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    logging.getLogger('datasets.AudiosetDataset').addHandler(RejectMediaFallback())
    factory.AudiosetDataset = LazyCorruptDataset


def splits(dataset):
    if dataset == 'ks50':
        return video_split()
    groups = defaultdict(list)
    for row in json.loads((ROOT / 'datasets/vggsound_list/test_list.json').read_text())['data']:
        groups[row['labels']].append(row['video_id'])
    rng = random.Random(20261206)
    calibration, confirmation, unused = [], [], []
    for label in sorted(groups):
        ids = sorted(groups[label]);rng.shuffle(ids)
        # Fixed balanced cross-task pilot: four videos/class in each disjoint split.
        n = min(4, len(ids) // 2)
        calibration.extend(ids[:n]);confirmation.extend(ids[n:2*n]);unused.extend(ids[2*n:])
    return {'dev': sorted(calibration), 'holdout': sorted(confirmation), 'unused': sorted(unused)}


def settings(dataset='ks50', seed=1):
    result = cfg.clone()
    result.merge_from_file(str(ROOT / 'cfgs' / (dataset + '_c') / 'dasp.yaml'))
    result.RNG_SEED = seed
    result.TEST.NUM_WORKERS = 4
    result.OPTIM.STEPS = 1
    result.freeze()
    return result


def loader(dataset, condition, severity=5, split='dev', seed=1, batch=64):
    selected = set(splits(dataset)[split])
    result = get_test_loader(setting='reset_each_shift', adaptation='dasp', dataset_name=dataset,
        data_root_dir='./data', domain_name=condition, domain_names_all=list(CONDITIONS.values()),
        severity=severity if condition else 0, num_examples=-1, rng_seed=seed,
        batch_size=batch, workers=4)
    result.dataset.samples = [row for row in result.dataset.samples if row['video_id'] in selected]
    ids = [row['video_id'] for row in result.dataset.samples]
    assert len(ids) == len(selected) and set(ids) == selected
    return result, ids


def seed_all(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    random.seed(seed);np.random.seed(seed)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK


def quadrant(ra, rv, thresholds):
    a, v = ra >= thresholds['audio'], rv >= thresholds['video']
    return 'both' if a and v else 'audio' if a else 'video' if v else 'clean'
