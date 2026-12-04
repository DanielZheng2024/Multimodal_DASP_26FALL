"""Fixed grid and paired confirmation for the second Kinetics50 round."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import ks50_dynamics as trial


def main(run):
    root = trial.evaluation.ROOT
    os.chdir(root)
    run = Path(run).resolve()
    started = time.perf_counter()
    status = {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat(), "jobs": []}

    def save():
        trial.evaluation.write_json(run / "status.json", status)

    def execute(phase, seed, variant):
        argv = [sys.executable, "-u", "experiments/ks50_dynamics.py", "--phase", phase,
                "--seed", str(seed), "--variant", variant, "--run-dir", str(run)]
        job = {"phase": phase, "seed": seed, "variant": variant, "argv": argv, "state": "running"}
        status["jobs"].append(job)
        save()
        t = time.perf_counter()
        with (run / f"{phase}-{seed}-{variant}.log").open("w") as f:
            result = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "OMP_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"})
        job.update(seconds=time.perf_counter()-t, exit_code=result.returncode,
                   state="complete" if result.returncode == 0 else "failed")
        save()
        if result.returncode:
            raise RuntimeError(f"Failed {phase}/{seed}/{variant}")
        data = json.loads((run / f"{phase}-{seed}-{variant}.json").read_text())
        assert data["complete"]
        print("JOB_COMPLETE " + json.dumps({"phase": phase, "seed": seed, "variant": variant,
                                           **data["summary"]}), flush=True)
        return data

    try:
        files = ["experiments/ks50_dynamics.py", "experiments/run_ks50_dynamics.py",
                 "experiments/ks50_adaptation.py", "experiments/ks50_single.py",
                 "methods/dasp.py", "models/cav_mae.py", "cfgs/ks50_c/dasp.yaml",
                 "datasets/ks50_list/test_list.json", "ckpt/cav-mae-ft-ks50.pth"]
        hashes = {name: trial.evaluation.digest(root/name) for name in files}
        protocol = {"variants": trial.VARIANTS, "hashes": hashes,
                    "splits": trial.evaluation.original.video_split(),
                    "development_seed": 1, "confirmation_seeds": [1,2,3],
                    "selection_rule": "Best simple control and best mechanism, each requiring >=0.2pp development mean gain and <=1pp clean drop. At most two. If a mechanism qualifies, also retain the best eligible simple control even if its gain is smaller, to separate mechanism from tuning.",
                    "batch_size": 64, "workers": 4, "severity": 5,
                    "setting": "reset_each_shift", "mixed_precision": True,
                    "calibration": json.loads((run/'calibration.json').read_text()),
                    "limitations": "Existing holdout reused from previous experiments; no tuning after this round's holdout results."}
        trial.evaluation.write_json(run / "protocol.json", protocol)
        development = {}
        for variant in trial.VARIANTS:
            development[variant] = execute("dev", 1, variant)
            if variant == "control":
                mismatches = {}
                for key, row in development["baseline"]["rows"].items():
                    r = development["control"]["rows"][key]
                    assert row["ids"] == r["ids"] and row["labels"] == r["labels"]
                    mismatches[key] = sum(a != b for a,b in zip(row["predictions"],r["predictions"]))
                trial.evaluation.write_json(run / "baseline-parity.json", mismatches)
                assert not any(mismatches.values()), "Control is not identical to original"
        baseline = development["baseline"]["summary"]
        eligible = [v for v in trial.VARIANTS if development[v]["summary"]["clean"] >= baseline["clean"]-.01]
        best = {}
        for role in ("simple", "mechanism"):
            names = [v for v in eligible if trial.VARIANTS[v]["role"] == role]
            best[role] = max(names, key=lambda v: development[v]["summary"]["corrupt_mean"]) if names else None
        selected = [v for v in best.values() if v and development[v]["summary"]["corrupt_mean"] >= baseline["corrupt_mean"]+.002]
        if best["mechanism"] in selected and best["simple"] not in selected and best["simple"]:
            selected.insert(0, best["simple"])
        selection = {"variants": selected, "frozen_utc": datetime.now(timezone.utc).isoformat(),
                     "script_sha256": hashes["experiments/ks50_adaptation.py"],
                     "intervention_sha256": hashes["experiments/ks50_dynamics.py"],
                     "splits": protocol["splits"],
                     "development_summaries": {k:v["summary"] for k,v in development.items()}}
        trial.evaluation.write_json(run / "selection.json", selection)
        print("SELECTION " + json.dumps(selected), flush=True)
        if selected:
            for seed in (1,2,3):
                reference = execute("holdout", seed, "baseline")
                for variant in selected:
                    result = execute("holdout", seed, variant)
                    for key, row in reference["rows"].items():
                        assert row["ids"] == result["rows"][key]["ids"]
                        assert row["labels"] == result["rows"][key]["labels"]
        assert all(trial.evaluation.digest(root/p) == h for p,h in hashes.items())
        status.update(state="complete", seconds=time.perf_counter()-started, selected=selected,
                      hashes_reverified=True, finished_utc=datetime.now(timezone.utc).isoformat())
        save()
        (run/'exit-code').write_text('0\n')
        print('EXPERIMENT_COMPLETE', flush=True)
    except Exception:
        status.update(state="failed", error=traceback.format_exc())
        save()
        (run/'exit-code').write_text('1\n')
        raise


if __name__ == '__main__':
    main(sys.argv[1])
