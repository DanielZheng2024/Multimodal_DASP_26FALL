"""Repeat only the full baseline after migration, preserving the old reference."""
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


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(directory):
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    parent = Path(directory).resolve()
    run = parent / "migration-check"
    run.mkdir(exist_ok=True)
    assert not (run / "full-1-baseline.json").exists()
    shutil.copy2(parent / "selection.json", run / "selection.json")
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "reason": "Resumed candidate differs from pre-shutdown partial traffic count by one video; repeat unchanged baseline in the current environment",
                "hashes": read(parent / "protocol.json")["hashes"],
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(run / "protocol.json", protocol)
    status = {"state": "queued", "jobs": []}
    write(run / "status.json", status)
    try:
        while True:
            state = read(parent / "full-status.json")["state"]
            if state == "complete":
                break
            if state in ("failed", "paused"):
                raise RuntimeError(f"Prerequisite state: {state}")
            time.sleep(5)
        for name, expected in protocol["hashes"].items():
            with (root / name).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
        argv = [sys.executable, "-u", "experiments/ks50_dynamics.py", "--phase", "full",
                "--seed", "1", "--variant", "baseline", "--run-dir", str(run)]
        job = {"variant": "baseline", "argv": argv, "state": "running"}
        status.update(state="running", jobs=[job], started_utc=datetime.now(timezone.utc).isoformat())
        write(run / "status.json", status)
        started = time.perf_counter()
        with (run / "full-1-baseline.log").open("w") as log:
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "OMP_NUM_THREADS": "4"})
        job.update(exit_code=result.returncode, seconds=time.perf_counter()-started,
                   state="complete" if result.returncode == 0 else "failed")
        assert result.returncode == 0
        baseline = read(run / "full-1-baseline.json")
        original = read(parent / "full-1-baseline.json")
        candidate = read(parent / "full-1-plastic_lr4.json")
        comparison = {}
        for condition, row in baseline["rows"].items():
            old, new = original["rows"][condition], candidate["rows"][condition]
            assert row["n"] == 2466 and row["ids"] == old["ids"] == new["ids"]
            assert row["labels"] == old["labels"] == new["labels"]
            comparison[condition] = {
                "baseline_prediction_mismatches": sum(a != b for a,b in zip(row["predictions"],old["predictions"])),
                "baseline_correct_difference": row["correct"]-old["correct"],
                "candidate_gain_pp": 100*(new["correct"]-row["correct"])/row["n"]}
        write(run / "comparison.json", comparison)
        status.update(state="complete", seconds=job["seconds"], finished_utc=datetime.now(timezone.utc).isoformat())
        write(run / "status.json", status)
        print(json.dumps({"baseline": baseline["summary"], "comparison": comparison}), flush=True)
    except Exception:
        status.update(state="failed", error=traceback.format_exc())
        write(run / "status.json", status)
        raise


if __name__ == "__main__":
    main(sys.argv[1])
