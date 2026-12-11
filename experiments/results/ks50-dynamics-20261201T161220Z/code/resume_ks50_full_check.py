"""Resume interrupted full-set checks without replacing completed results."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(directory):
    root = Path(__file__).resolve().parents[1]
    run = Path(directory).resolve()
    os.chdir(root)
    status_file = run / "full-status.json"
    status = read(status_file)
    assert status["state"] == "paused", "Resume only a recorded user pause"
    for parent in (run, run / "feature-cap"):
        assert read(parent / "status.json")["state"] == "complete"
        for name, expected in read(parent / "protocol.json")["hashes"].items():
            assert digest(root / name) == expected, f"Changed experiment input: {name}"

    resumed = datetime.now(timezone.utc)
    archive = run / "interrupted" / resumed.strftime("before-resume-%Y%m%dT%H%M%SZ")
    archive.mkdir(parents=True, exist_ok=False)
    for name in ("full-status.json", "pause.json", "artifacts.sha256.json"):
        if (run / name).exists():
            shutil.copy2(run / name, archive / name)
    for job in status["jobs"]:
        target = Path(job["run_dir"]).resolve()
        assert target == run or target == run / "feature-cap"
        result_file = target / f"full-1-{job['variant']}.json"
        if job["state"] == "complete":
            result = read(result_file)
            assert result["complete"] and all(row["n"] == 2466 for row in result["rows"].values())
            continue
        assert job["state"] == "interrupted_by_user"
        assert not result_file.exists(), "A result exists for the interrupted job; inspect it first"
        for suffix in ("partial.json", "log"):
            source = target / f"full-1-{job['variant']}.{suffix}"
            if source.exists():
                destination = archive / target.relative_to(run) / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                source.rename(destination)
        job["previous_attempt"] = {"state": job["state"], "archive": str(archive)}
        job["state"] = "pending"

    status.update(state="running", resumed_utc=resumed.isoformat(),
                  resume_script_sha256=digest(Path(__file__)),
                  resume_note="Restart interrupted online adaptation from initialization; completed jobs reused unchanged")

    def save():
        temporary = status_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        temporary.replace(status_file)

    save()
    started = time.perf_counter()
    try:
        for job in status["jobs"]:
            if job["state"] == "complete":
                continue
            job.update(state="running", resumed_utc=datetime.now(timezone.utc).isoformat())
            save()
            target = Path(job["run_dir"])
            argv = list(job["argv"])
            argv[0] = sys.executable
            job["argv"] = argv
            before = time.perf_counter()
            with (target / f"full-1-{job['variant']}.log").open("w") as log:
                process = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                                         env={**os.environ, "OMP_NUM_THREADS": "4"})
            job.update(exit_code=process.returncode, seconds=time.perf_counter()-before,
                       state="complete" if process.returncode == 0 else "failed")
            save()
            if process.returncode:
                raise RuntimeError(f"Resumed job failed: {job['variant']}")
            payload = read(target / f"full-1-{job['variant']}.json")
            assert payload["complete"] and all(row["n"] == 2466 for row in payload["rows"].values())
            print("FULL_COMPLETE " + json.dumps({"variant": job["variant"], **payload["summary"]}), flush=True)
        status.update(state="complete", seconds=sum(j["seconds"] for j in status["jobs"]),
                      resume_seconds=time.perf_counter()-started,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        save()
        print("RESUME_COMPLETE", flush=True)
    except Exception:
        status.update(state="failed", error=traceback.format_exc())
        save()
        raise


if __name__ == "__main__":
    main(sys.argv[1])
