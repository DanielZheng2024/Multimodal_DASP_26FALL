"""Seal an audited, stopped phase-three run and create a transport archive."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile


def read(path):
    return path.read_text(encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def main(directory):
    run = Path(directory).resolve()
    root = run.parents[1]
    assert not (run / "artifact-manifest.json").exists(), "Run already sealed"
    audit = json.loads(read(run / "final-audit.json"))
    analysis = json.loads(read(run / "additional-analysis.json"))
    protocol = json.loads(read(run / "protocol.json"))
    assert audit["complete"] and analysis["complete"]
    scopes = (".", "pair-audit", "numeric-repeat", "modality-control", "vgg-ln-transfer")
    for scope in scopes:
        base = run / scope
        assert json.loads(read(base / "status.json"))["state"] == "complete", scope
        assert read(base / "exit-code").strip() == "0", scope
    pid = int(read(run / "numerics-recovery-pid").strip())
    process = Path("/proc") / str(pid)
    if process.exists():
        state = read(process / "stat").rsplit(")", 1)[1].split()[0]
        assert state == "Z", "Numerical recovery controller has not exited"
    assert digest(root / "experiments/audit_phase3.py") == audit["audit_script_sha256"]
    assert digest(root / "experiments/analyze_phase3.py") == analysis["analysis_script_sha256"]

    snapshots = {}

    def snapshot(source, relative, expected=None):
        actual = digest(source)
        if expected is not None:
            assert actual == expected, str(source)
        target = run / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert digest(target) == actual, str(target)
        else:
            shutil.copy2(source, target)
        snapshots[relative] = actual

    for relative, sha in protocol["hashes"].items():
        if relative.startswith("ckpt/"):
            continue
        snapshot(root / relative, "code/frozen-inputs/" + relative, sha)
    for name in ("resume_phase3.py", "resume_phase3_numerics.py", "phase3_amp_entry.py",
                 "smoke_phase3_vgg_amp.py", "analyze_phase3.py", "audit_phase3.py",
                 "archive_phase3.py", "verify_phase3_archive.py", "RUN_PHASE3.md"):
        snapshot(root / "experiments" / name, "code/finalization/" + name)
    for source, sha in protocol["auxiliary_hashes"].items():
        source = Path(source)
        if source.name in ("fast_glass.py", "glass_kernel.c", "glass_kernel.so"):
            snapshot(source, "code/auxiliary/" + source.name, sha)

    query = subprocess.run([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    compute = subprocess.run([
        "nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    environment = {
        "python": sys.version, "platform": platform.platform(),
        "packages": sorted([
            {"name": package.metadata["Name"], "version": package.version}
            for package in importlib.metadata.distributions()
        ], key=lambda item: item["name"].lower()),
        "gpu_query_columns": "name,driver_version,memory.total,memory.used,utilization.gpu",
        "gpu_query": query.stdout.strip().splitlines(),
        "compute_processes": compute.stdout.strip().splitlines(),
    }
    write(run / "final-environment.json", environment)
    write(run / "seal.json", {
        "complete": True, "created_utc": datetime.now(timezone.utc).isoformat(),
        "scopes": scopes, "controller_stopped": True,
        "final_audit_sha256": digest(run / "final-audit.json"),
        "additional_analysis_sha256": digest(run / "additional-analysis.json"),
        "snapshots": snapshots,
        "omitted_assets": "Dataset media, model weights and existing corruption assets stay on the server; hashes are recorded in protocol and media manifests.",
    })
    files = {}
    for path in sorted(run.rglob("*")):
        assert not path.is_symlink(), str(path)
        if path.is_file():
            files[path.relative_to(run).as_posix()] = {
                "bytes": path.stat().st_size, "sha256": digest(path)}
    manifest = run / "artifact-manifest.json"
    write(manifest, {"created_utc": datetime.now(timezone.utc).isoformat(), "files": files})
    archive = run.parent / (run.name + "-complete-20261207.tar.gz")
    assert not archive.exists(), str(archive)
    with archive.open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w:gz") as bundle:
            bundle.add(run, arcname=run.name)
    # Recheck the source tree after compression to detect late writers.
    assert {p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()} == set(files) | {manifest.name}
    for relative, metadata in files.items():
        path = run / relative
        assert path.stat().st_size == metadata["bytes"] and digest(path) == metadata["sha256"], relative
    proof = {
        "complete": True, "archive": archive.name, "bytes": archive.stat().st_size,
        "sha256": digest(archive), "manifest_sha256": digest(manifest),
        "files": len(files) + 1, "payload_bytes": sum(item["bytes"] for item in files.values()),
        "formal_jobs": audit["total_formal_jobs"], "conditions": audit["total_conditions"],
        "scored_instances": audit["total_scored_instances"],
    }
    write(archive.with_suffix(archive.suffix + ".json"), proof)
    print(json.dumps(proof))


if __name__ == "__main__":
    main(sys.argv[1])
