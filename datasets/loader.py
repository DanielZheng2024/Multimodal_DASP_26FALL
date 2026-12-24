"""Dataset order, corruption conditions and CAV-MAE input transforms."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path

import torchaudio
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from .corruptions import corrupt_audio, corrupt_video

SPLITS = Path(__file__).parent / "splits"
AUDIO = ("gaussian_noise", "traffic", "rain")
VIDEO = ("gaussian_noise", "glass_blur", "fog")
TRANSFORM = transforms.Compose(
    [
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


@dataclass(frozen=True)
class Clip:
    name: str
    label: int
    audio: int = 0
    video: int = 0

    @property
    def group(self):
        return ("clean", "single", "both")[int(self.audio > 0) + int(self.video > 0)]


def manifest(name):
    with (SPLITS / f"{name}.csv").open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def ordered_clips(dataset, seed, split):
    rows = manifest(dataset)
    # Filtering after shuffling preserves the full dataset's online order.
    random.Random(seed).shuffle(rows)
    return [Clip(r["clip"], int(r["label"])) for r in rows if split == "all" or r["split"] == split]


def conditions(baseline):
    yield "clean", None, None
    if baseline:
        for audio, video in zip(AUDIO, VIDEO):
            yield "video_" + video, None, video
            yield "audio_" + audio, audio, None
        return
    for video in VIDEO:
        yield "video_" + video, None, video
    for audio in AUDIO:
        yield "audio_" + audio, audio, None
    for audio in AUDIO:
        for video in VIDEO:
            yield f"dual_{audio}_{video}", audio, video


def fbank(file):
    wave, rate = torchaudio.load(file)
    mel = torchaudio.compliance.kaldi.fbank(
        wave - wave.mean(),
        htk_compat=True,
        sample_frequency=rate,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=128,
        dither=0.0,
        frame_shift=10,
    )
    mel = F.pad(mel[:1024], (0, 0, 0, max(0, 1024 - len(mel))))
    return (mel + 5.081) / 4.4849


class Media(Dataset):
    def __init__(self, root, dataset, config, clips, pair=(None, None), prepared=False):
        self.root = root
        self.dataset = dataset
        self.config = config
        self.clips = clips
        self.pair = pair
        self.prepared = prepared

    def __len__(self):
        return len(self.clips)

    def media(self, folder, filename, kind, level, transform):
        if level == 0:
            return self.root / folder / filename
        if self.prepared:
            return self.root / f"{folder}-C" / kind / f"severity_{level}" / filename
        return transform(self.root / folder / filename, self.dataset, kind, level)

    def __getitem__(self, index):
        clip = self.clips[index]
        sound, effect = self.pair
        audio = self.media(
            self.config["audio"], clip.name + ".wav", sound, clip.audio, corrupt_audio
        )
        frame = self.media(
            self.config["video"], f"frame_5/{clip.name}.jpg", effect, clip.video, corrupt_video
        )
        with Image.open(frame) as image:
            video = TRANSFORM(image.convert("RGB"))
        return fbank(audio), video, clip.label
