"""Six DASP corruptions, deterministic for each clip and severity."""

import hashlib
from functools import cache
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image
from pydub import AudioSegment
from scipy.ndimage import gaussian_filter
from torchvision import transforms

NOISE_STD = (0.08, 0.12, 0.18, 0.26, 0.38)
CROP = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


def generator(dataset, modality, kind, severity, filename):
    key = f"{dataset}/{modality}/{kind}/{severity}/{filename}"
    seed = hashlib.blake2s(key.encode(), digest_size=4).digest()
    return np.random.RandomState(int.from_bytes(seed, "little"))


@cache
def background(kind):
    return AudioSegment.from_wav(Path(__file__).parent / "assets" / f"{kind}.wav")


def corrupt_audio(path, dataset, kind, severity):
    buffer = BytesIO()
    if kind == "gaussian_noise":
        wave, rate = sf.read(path)
        rng = generator(dataset, "audio", kind, severity, path.name)
        noise = rng.normal(0, NOISE_STD[severity - 1], len(wave))
        wave += noise[:, None] if wave.ndim == 2 else noise
        sf.write(buffer, wave, rate, format="WAV", subtype="PCM_16")
    else:
        audio = AudioSegment.from_wav(path)
        noise = background(kind)
        if len(noise) < len(audio):
            noise *= len(audio) // len(noise) + 1
        gain = (1, 2, 4, 6, 8)[severity - 1]
        audio.overlay(noise[: len(audio)].apply_gain(gain)).export(buffer, format="wav")
    buffer.seek(0)
    return buffer


def plasma(rng, decay):
    """Diamond-square fog texture on the 256-pixel crop grid."""
    grid = np.empty((256, 256), dtype=np.float32)
    grid[0, 0] = 0
    step, scale = 256, 100

    def jitter(total):
        noise = rng.uniform(-scale, scale, total.shape).astype(np.float32)
        return total / 4 + scale * noise

    while step >= 2:
        half = step // 2
        corners = grid[::step, ::step]
        centers = grid[half::step, half::step]
        sides = corners + np.roll(corners, -1, axis=0)
        centers[:] = jitter(sides + np.roll(sides, -1, axis=1))
        vertical = centers + np.roll(centers, 1, axis=0)
        horizontal = corners + np.roll(corners, -1, axis=1)
        grid[::step, half::step] = jitter(vertical + horizontal)
        horizontal = centers + np.roll(centers, 1, axis=1)
        grid[half::step, ::step] = jitter(horizontal + sides)
        step //= 2
        scale /= decay
    grid -= grid.min()
    return grid / grid.max()


def glass_blur(image, rng, severity):
    sigma, radius, passes = ((0.7, 1, 2), (0.9, 2, 1), (1.0, 2, 3), (1.1, 3, 2), (1.5, 4, 2))[
        severity - 1
    ]

    def smooth(x):
        return gaussian_filter(x, (sigma, sigma, 0), mode="nearest")

    pixels = np.uint8(smooth(image) * 255)
    height, width = image.shape[:2]
    # DASP's in-place view assignment copies one pixel at a time in reverse order.
    # Propagate indices in that order, then gather RGB values once.
    y, x = np.mgrid[height - radius : radius : -1, width - radius : radius : -1]
    dest = np.tile((y * width + x).ravel(), passes)
    dx, dy = rng.randint(-radius, radius, size=(len(dest), 2), dtype=np.int64).T
    src = dest + dx + width * dy
    indices = list(range(height * width))
    for i, j in zip(dest.tolist(), src.tolist()):
        indices[i] = indices[j]
    moved = pixels.reshape(-1, 3)[indices].reshape(image.shape)
    return np.clip(smooth(moved / 255.0), 0, 1)


def corrupt_video(path, dataset, kind, severity):
    rng = generator(dataset, "video", kind, severity, path.name)
    with Image.open(path) as frame:
        image = np.array(CROP(frame.convert("RGB")), dtype=np.float32) / 255.0
    if kind == "gaussian_noise":
        noise = rng.normal(size=image.shape, scale=NOISE_STD[severity - 1])
        image = np.clip(image + noise, 0, 1)
    elif kind == "fog":
        amount, decay = ((1.5, 2), (2, 2), (2.5, 1.7), (2.5, 1.5), (3, 1.4))[severity - 1]
        peak = image.max()
        image += amount * plasma(rng, decay)[:224, :224, None]
        image = np.clip(image * peak / (peak + amount), 0, 1)
    elif kind == "glass_blur":
        image = glass_blur(image, rng, severity)

    buffer = BytesIO()
    Image.fromarray(np.uint8(image * 255)).save(buffer, format="JPEG", quality=85, optimize=True)
    buffer.seek(0)
    return buffer
