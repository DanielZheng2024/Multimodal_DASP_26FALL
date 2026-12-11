"""Verify a pinned archive, preserve earlier downloads, and check local sources."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(archive, expected_archive, expected_manifest, workspace):
    archive = archive.resolve()
    workspace = workspace.resolve()
    proof = json.loads(archive.with_suffix(archive.suffix + ".json").read_text())
    assert archive.stat().st_size == proof["bytes"]
    assert digest(archive) == proof["sha256"] == expected_archive
    assert proof["manifest_sha256"] == expected_manifest
    with tarfile.open(archive) as bundle:
        members = bundle.getmembers()
        names = [member.name for member in members]
        assert len(names) == len(set(names)), "Duplicate archive members"
        manifests = [member for member in members if member.name.endswith("/artifact-manifest.json")]
        assert len(manifests) == 1 and manifests[0].isfile()
        manifest_member = manifests[0]
        assert manifest_member.size < 16 * 1024 * 1024
        manifest_bytes = bundle.extractfile(manifest_member).read()
        assert hashlib.sha256(manifest_bytes).hexdigest() == expected_manifest
        manifest = json.loads(manifest_bytes)
        run_name = PurePosixPath(manifest_member.name).parts[0]
        assert manifest_member.name == run_name + "/artifact-manifest.json"
        destination = archive.parent / run_name
        assert not destination.is_symlink()
        destination = destination.resolve()
        assert destination.parent == archive.parent
        files = dict(manifest["files"])
        files["artifact-manifest.json"] = {"bytes": len(manifest_bytes), "sha256": expected_manifest}
        assert len(files) == proof["files"]
        expected_names = {run_name + "/" + relative for relative in files}
        assert {member.name for member in members if member.isfile()} == expected_names
        for member in members:
            parts = PurePosixPath(member.name).parts
            assert parts and parts[0] == run_name
            assert not any(part in (".", "..") for part in parts)
            assert "\\" not in member.name and ":" not in member.name
            assert member.isfile() or member.isdir(), member.name
            assert (archive.parent / member.name).resolve().is_relative_to(destination)
        existing = {}
        if destination.exists():
            for path in destination.rglob("*"):
                assert not path.is_symlink(), str(path)
                if path.is_file():
                    relative = path.relative_to(destination).as_posix()
                    assert relative in files, relative
                    actual = digest(path)
                    assert actual == files[relative]["sha256"], relative
                    existing[relative] = actual
        for member in members:
            if not member.isfile():
                continue
            relative = member.name[len(run_name) + 1:]
            metadata = files[relative]
            assert member.size == metadata["bytes"], relative
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as stream:
                content = stream.read()
            assert hashlib.sha256(content).hexdigest() == metadata["sha256"], relative
            if relative not in existing:
                with target.open("xb") as stream:
                    stream.write(content)
    actual_files = {path.relative_to(destination).as_posix() for path in destination.rglob("*") if path.is_file()}
    assert actual_files == set(files)
    for relative, metadata in files.items():
        path = destination / relative
        assert path.stat().st_size == metadata["bytes"] and digest(path) == metadata["sha256"], relative

    comparisons = {}

    def compare(relative, snapshot, exact_required):
        local = workspace / relative
        assert local.is_file(), str(local)
        left, right = local.read_bytes(), snapshot.read_bytes()
        exact = left == right
        if not exact:
            assert not exact_required and left.replace(b"\r\n", b"\n") == right.replace(b"\r\n", b"\n"), relative
        comparisons[relative] = "exact" if exact else "line_endings_only"

    seal = json.loads((destination / "seal.json").read_text())
    for relative, sha in seal["snapshots"].items():
        snapshot = destination / relative
        assert digest(snapshot) == sha, relative
        if relative.startswith("code/frozen-inputs/"):
            source = relative.removeprefix("code/frozen-inputs/")
            compare(source, snapshot, source.startswith("experiments/"))
        elif relative.startswith("code/finalization/"):
            compare("experiments/" + snapshot.name, snapshot, True)
    for folder in ("pair-audit", "numeric-repeat", "modality-control", "vgg-ln-transfer"):
        for snapshot in (destination / folder / "code").glob("*.py"):
            compare("experiments/" + snapshot.name, snapshot, True)
    report = {
        "complete": True, "verified_utc": datetime.now(timezone.utc).isoformat(),
        "archive_sha256": expected_archive, "manifest_sha256": expected_manifest,
        "files": len(files), "exact_file_tree": True, "preserved_previous_files": len(existing),
        "payload_bytes": sum(item["bytes"] for item in files.values()),
        "local_source_comparisons": comparisons,
        "source_files_exact": sum(value == "exact" for value in comparisons.values()),
        "source_files_line_endings_only": sum(value == "line_endings_only" for value in comparisons.values()),
        "formal_jobs": proof["formal_jobs"], "conditions": proof["conditions"],
        "scored_instances": proof["scored_instances"],
    }
    output = archive.parent / (run_name + "-local-verification.json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "local_source_comparisons"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    main(arguments.archive, arguments.sha256, arguments.manifest_sha256, arguments.workspace)
