"""Check the portable memory overlay against the official on-disk WAV output."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import wave
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.baseline.audio_overlay import virtual_external_noise
from preprocess.make_corruptions_audio import apply_external_noise


def write_wave(path,samples,rate):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as out:
        out.setnchannels(samples.shape[1] if samples.ndim==2 else 1)
        out.setsampwidth(2);out.setframerate(rate);out.writeframes(samples.astype('<i2').tobytes())


def main():
    rng=np.random.default_rng(20261203);records=[]
    with tempfile.TemporaryDirectory(prefix='dasp-baseline-overlay-') as temp:
        root=Path(temp);noise=root/'noise'
        write_wave(noise/'traffic.wav',rng.integers(-500,500,5000),16000)
        write_wave(noise/'rain.wav',rng.integers(-500,500,(5000,2)),22050)
        for corruption in ['traffic','rain']:
            for samples in [2400,16000]:
                source=root/'audio_test'/f'{corruption}-{samples}.wav'
                write_wave(source,rng.integers(-1000,1000,samples),16000)
                for severity in [1,5]:
                    missing=root/'audio_test-C'/corruption/f'severity_{severity}'/source.name
                    actual=virtual_external_noise(missing,noise)
                    assert actual is not None
                    with actual:payload=actual.read()
                    expected=root/'expected.wav'
                    apply_external_noise(str(source),str(noise/f'{corruption}.wav'),str(expected),severity)
                    assert payload==expected.read_bytes(),(corruption,samples,severity)
                    records.append({'corruption':corruption,'samples':samples,'severity':severity,
                                    'wav_sha256':hashlib.sha256(payload).hexdigest(),'bytes_equal':True})
                # Existing media must use the original file, without adding noise again.
                missing.parent.mkdir(parents=True,exist_ok=True);missing.write_bytes(payload)
                assert virtual_external_noise(missing,noise) is None
        assert virtual_external_noise(root/'audio_test-C/gaussian_noise/severity_5/missing.wav',noise) is None
    print(json.dumps({'cases':records,'all_passed':True,'scope':'PCM WAV equivalence; not a GPU inference replay'},indent=2))


if __name__=='__main__':main()
