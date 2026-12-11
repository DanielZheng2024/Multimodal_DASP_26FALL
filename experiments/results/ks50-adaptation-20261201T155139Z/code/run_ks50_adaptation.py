"""Run a fixed development grid, then confirm at most one candidate per family."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import ks50_adaptation as experiment


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    run = Path(sys.argv[1]).resolve()
    run.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    started = time.perf_counter()
    all_jobs = []
    status = {"started_utc": now(), "state": "running", "jobs": all_jobs}

    def save():
        experiment.write_json(run / "status.json", status)

    def execute(phase, seed, variant):
        argv = [sys.executable, "experiments/ks50_adaptation.py", "--phase", phase,
                "--seed", str(seed), "--variant", variant, "--run-dir", str(run)]
        job = {"phase": phase, "seed": seed, "variant": variant, "argv": argv,
               "started_utc": now(), "state": "running"}
        all_jobs.append(job)
        save()
        t = time.perf_counter()
        with (run / f"{phase}-{seed}-{variant}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, env={**os.environ,
                                    "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4"})
        job.update({"exit_code": result.returncode, "seconds": time.perf_counter() - t,
                    "finished_utc": now(), "state": "complete" if result.returncode == 0 else "failed"})
        save()
        if result.returncode:
            raise RuntimeError(f"Failed {phase}/{seed}/{variant}; see its log")
        payload = json.loads((run / f"{phase}-{seed}-{variant}.json").read_text())
        assert payload["complete"]
        print("JOB_COMPLETE " + json.dumps({"phase": phase, "seed": seed,
              "variant": variant, **payload["summary"]}), flush=True)
        return payload

    try:
        tracked = ["experiments/ks50_adaptation.py", "experiments/run_ks50_adaptation.py",
                   "experiments/ks50_single.py", "methods/dasp.py", "models/cav_mae.py",
                   "cfgs/ks50_c/dasp.yaml", "datasets/ks50_list/test_list.json",
                   "ckpt/cav-mae-ft-ks50.pth"]
        hashes = {p: experiment.digest(ROOT / p) for p in tracked}
        protocol = {
            "created_utc": now(), "variants": experiment.VARIANTS,
            "splits": experiment.original.video_split(), "hashes": hashes,
            "batch_size": 64, "num_workers": 4, "severity": 5,
            "setting": "reset_each_shift", "development_seed": 1,
            "confirmation_seeds": [1, 2, 3],
            "teacher_selection": "source reliable-modality max probability >= .7 and weak-view top-1 agreement",
            "entropy_selection": "joint normalized entropy < .5; optional weak-view top-1 agreement; at least 4 selected samples",
            "selection_rule": "best per family with development corrupt mean gain >= .001 and clean drop <= .01; at most three; no tuning after confirmation",
            "limitations": "holdout was used in previous experiments; VGGSound remains a separate external check",
        }
        experiment.write_json(run / "protocol.json", protocol)
        baseline = execute("dev", 1, "baseline")
        diagnosis = execute("dev", 1, "diagnostic")
        mismatches = {}
        for condition, row in baseline["rows"].items():
            other = diagnosis["rows"][condition]
            assert row["ids"] == other["ids"] and row["labels"] == other["labels"]
            mismatches[condition] = sum(a != b for a, b in zip(row["predictions"], other["predictions"]))
        experiment.write_json(run / "baseline-parity.json", mismatches)
        assert not any(mismatches.values()), "Instrumented baseline changed predictions"
        development = {"baseline": baseline, "diagnostic": diagnosis}
        for variant in experiment.VARIANTS:
            if variant not in development:
                development[variant] = execute("dev", 1, variant)
        selected = []
        for family in ("guide", "select", "plastic"):
            names = [name for name, policy in experiment.VARIANTS.items() if policy["kind"] == family]
            valid = [name for name in names
                     if development[name]["summary"]["clean"] >= baseline["summary"]["clean"] - .01]
            best = max(valid, key=lambda name: development[name]["summary"]["corrupt_mean"]) if valid else None
            if best and development[best]["summary"]["corrupt_mean"] >= baseline["summary"]["corrupt_mean"] + .001:
                selected.append(best)
        selection = {"frozen_utc": now(), "variants": selected,
                     "script_sha256": hashes["experiments/ks50_adaptation.py"],
                     "splits": protocol["splits"],
                     "development_summaries": {k: v["summary"] for k, v in development.items()}}
        experiment.write_json(run / "selection.json", selection)
        print("SELECTION " + json.dumps(selected), flush=True)
        for seed in (1, 2, 3):
            if selected:
                reference = execute("holdout", seed, "baseline")
                for variant in selected:
                    result = execute("holdout", seed, variant)
                    for condition, row in reference["rows"].items():
                        assert row["ids"] == result["rows"][condition]["ids"]
                        assert row["labels"] == result["rows"][condition]["labels"]
        assert all(experiment.digest(ROOT / p) == sha for p, sha in hashes.items()), "Input changed during experiment"
        status.update({"state": "complete", "finished_utc": now(), "seconds": time.perf_counter() - started,
                       "selected": selected, "hashes_reverified": True})
        save()
        (run / "exit-code").write_text("0\n")
        print("EXPERIMENT_COMPLETE", flush=True)
    except Exception:
        status.update({"state": "failed", "finished_utc": now(), "error": traceback.format_exc()})
        save()
        (run / "exit-code").write_text("1\n")
        raise


if __name__ == "__main__":
    main()
