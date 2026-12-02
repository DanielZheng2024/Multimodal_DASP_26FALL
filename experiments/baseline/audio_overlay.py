"""Use the official external-noise operator when VGGSound noise WAVs are virtual.

The historical baseline used a server-only prep/run_dual.py wrapper. This
portable replacement calls the unchanged upstream operator with a BytesIO
destination; the downstream spectrogram code remains AudiosetDataset's own.
"""
from io import BytesIO
from pathlib import Path


def virtual_external_noise(audio_path, noise_directory):
    path = Path(audio_path)
    if path.is_file() or len(path.parents) < 3:
        return None
    if path.parents[2].name != 'audio_test-C':
        return None
    corruption = path.parents[1].name
    if corruption not in {'traffic', 'rain'}:
        return None
    severity_name = path.parent.name
    if severity_name not in {f'severity_{i}' for i in range(1, 6)}:
        raise ValueError(f'Unsupported severity folder: {severity_name}')
    source = path.parents[2].with_name('audio_test') / path.name
    noise = Path(noise_directory) / f'{corruption}.wav'
    if not source.is_file() or not noise.is_file():
        raise FileNotFoundError(f'Missing source audio or noise for {path}')
    from preprocess.make_corruptions_audio import apply_external_noise
    result = BytesIO()
    apply_external_noise(str(source), str(noise), result, int(severity_name[-1]))
    result.seek(0)
    return result
