"""Rebuild the pinned experiment workspace locally. No model imports or downloads."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile

from tools.prepare_inputs import clips
from tools.protocol import VERSION, WEIGHTS, atomic, digest, plan

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCE_SHA = "67de4d47b017e1ec89c59916ea9c37db82c8107206c10fa2c619afa3ddd351ec"
MEDIA_SHA = "8f92fe0dc9d8af9810407ac85c3bcef786c66a0c494c9d04bf911836d10cddc1"


def manifest(hashes, expected, label):
    """Fingerprint the sorted list of (relative path, SHA-256) pairs."""
    rows = "".join(f"{hashes[k]}  {k}\n" for k in sorted(hashes)).encode()
    if hashlib.sha256(rows).hexdigest() != expected:
        raise ValueError(f"{label} differs from the published experiment")
    return rows


def snapshot():
    # Read the pinned revision rather than another copy of the backbone or README.
    archive = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "archive", "--format=zip", VERSION],
        cwd=REPO,
    )
    files = {}
    with ZipFile(BytesIO(archive)) as z:
        for entry in z.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            data = z.read(entry)
            # The recorded GPU run used a Windows export. Preserve both WAVs exactly.
            if not name.endswith(".wav"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            files[name] = data
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    return files, manifest(hashes, SOURCE_SHA, "Git snapshot")


def media_manifest(data):
    ids = clips(REPO)
    files = [f"audio_test/{k}.wav" for k in ids]
    files.extend(f"image_mulframe_test/frame_5/{k}.jpg" for k in ids)
    return manifest({k: digest(data / k) for k in files}, MEDIA_SHA, "VGGSound files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "data/VGGSound")
    parser.add_argument("--ckpt", type=Path, default=REPO / "ckpt")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/mixed_supplement")
    parser.add_argument("--check", action="store_true", help="Verify the Git snapshot only")
    args = parser.parse_args()
    files, sources = snapshot()
    print(f"Verified {len(files)} files from {VERSION}.")
    if args.check:
        return
    out = args.output.resolve()
    if out.exists():
        parser.error(f"{out} exists. Resume the existing run or use a fresh --output.")
    data, ckpt = args.data.resolve(), args.ckpt.resolve()
    if digest(ckpt / "cav-mae-ft-vgg.pth") != WEIGHTS:
        parser.error("Unexpected VGGSound checkpoint")
    media = media_manifest(data)
    out.mkdir(parents=True)
    (out / "data").symlink_to(data, target_is_directory=True)
    (out / "ckpt").symlink_to(ckpt, target_is_directory=True)
    (out / "outputs").mkdir()
    for name, content in files.items():
        target = out / "code" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    for folder in ("tools", "review"):
        (out / folder).mkdir()
        for src in (HERE / folder).iterdir():
            if src.suffix in (".py", ".sh"):
                (out / folder / src.name).write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    meta = out / "metadata"
    atomic(meta / "plan.json", plan())
    (meta / "source.sha256").write_bytes(sources)
    (meta / "media.sha256").write_bytes(media)
    print(f"Verified weights and {len(media.splitlines())} media files. Prepared {out}.")


if __name__ == "__main__":
    main()
