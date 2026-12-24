"""Fixed VGGSound streams with independent audio and video severities."""

from .loader import Clip, manifest


def streams(config):
    labels = {r["clip"]: int(r["label"]) for r in manifest("vggsound")}
    references = manifest("references")
    for name, pairs in config["streams"].items():
        reference = [Clip(r[name], labels[r[name]]) for r in references]
        clips = [
            Clip(r["clip"], labels[r["clip"]], int(r["audio_severity"]), int(r["video_severity"]))
            for r in manifest(name)
        ]
        for pair in pairs:
            yield f"{name}_{pair}", config["pairs"][pair], clips, reference
