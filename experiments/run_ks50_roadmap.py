"""Freeze, execute, select, and verify a bounded roadmap pilot."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import ks50_roadmap as trial

CODE = ["dasp_roadmap.py", "ks50_roadmap.py", "smoke_ks50_roadmap.py",
        "diagnose_ks50_roadmap.py", "run_ks50_roadmap.py", "summarize_ks50_roadmap.py",
        "ROADMAP_EXECUTION_PLAN.md", "ks50_adaptation.py", "ks50_single.py"]


def read(path):
    return json.loads(path.read_text())


def main(directory):
    trial.setup()
    run = Path(directory).resolve()
    assert not (run / "protocol.json").exists(), "Use a new run; never overwrite a frozen pilot"
    smoke = read(run / "smoke.json")
    assert smoke["complete"] and smoke["method_sha256"] == trial.evaluation.digest(trial.ROOT / "experiments/dasp_roadmap.py")
    files = ["experiments/" + name for name in CODE] + [
        "methods/dasp.py", "methods/base.py", "models/cav_mae.py", "models/model.py",
        "conf.py", "cfgs/ks50_c/dasp.yaml", "datasets/ks50_list/test_list.json",
        "datasets/data_loading.py", "datasets/corruption_datasets.py", "datasets/AudiosetDataset.py",
        "ckpt/cav-mae-ft-ks50.pth"]
    hashes = {name: trial.evaluation.digest(trial.ROOT / name) for name in files}
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "variants": trial.VARIANTS,
                "hashes": hashes, "splits": trial.evaluation.original.video_split(),
                "conditions": trial.CONDITIONS, "batch_size": 64, "development_seed": 1,
                "confirmation_seeds": [1, 2, 3], "label_usage": "Offline diagnosis and scoring only",
                "selection_rule": "At most one best A1 and one best queue family candidate; dev >=0.2pp over original and LR4, per modality >=-0.2pp against LR4, exact clean parity. Queue also >=0.1pp over diversity-scaling control. Both family winners receive two-order development stress diagnostics regardless of eligibility. Eligible candidates must have nonnegative late mean gain in each order; per-modality late gain >=-0.2pp in each order. Confirm at most one, ranked by mean late gain, then dev mean.",
                "stress": "Each modality independently starts at source; 3x498 development videos, no reset between conditions, forward and reverse orders. Repeated videos are a development diagnostic.",
                "confirmation": "Previously observed 1968-video holdout; repeated confirmation, not independent new test."}
    trial.evaluation.write_json(run / "protocol.json", protocol)
    snapshot = run / "code"
    snapshot.mkdir()
    for name in CODE:
        shutil.copy2(trial.ROOT / "experiments" / name, snapshot / name)
    status = {"state": "running", "jobs": [], "started_utc": datetime.now(timezone.utc).isoformat()}
    started = time.perf_counter()
    def save():
        trial.evaluation.write_json(run / "status.json", status)
    def execute(script, argv, label):
        job = {"label": label, "state": "running", "argv": [sys.executable, "-u", "experiments/" + script, *argv]}
        status["jobs"].append(job)
        save()
        before = time.perf_counter()
        with (run / (label + ".log")).open("x") as log:
            result = subprocess.run(job["argv"], cwd=trial.ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "OMP_NUM_THREADS": "4"})
        job.update(state="complete" if result.returncode == 0 else "failed", exit_code=result.returncode,
                   seconds=time.perf_counter() - before)
        save()
        assert result.returncode == 0, f"Failed: {label}; see log"
    def evaluate(phase, seed, variant):
        label = f"{phase}-{seed}-{variant}"
        execute("ks50_roadmap.py", ["--phase", phase, "--seed", str(seed), "--variant", variant,
                                    "--run-dir", str(run)], label)
        result = read(run / (label + ".json"))
        assert result["complete"]
        print("JOB_COMPLETE " + json.dumps({"label": label, **result["summary"]}), flush=True)
        return result
    save()
    try:
        execute("diagnose_ks50_roadmap.py", [str(run)], "diagnostics")
        development = {}
        for name in trial.VARIANTS:
            development[name] = evaluate("dev", 1, name)
            if name == "control":
                parity = {}
                for key, row in development["baseline"]["rows"].items():
                    control = development[name]["rows"][key]
                    assert row["ids"] == control["ids"] and row["labels"] == control["labels"]
                    parity[key] = sum(a != b for a, b in zip(row["predictions"], control["predictions"]))
                trial.evaluation.write_json(run / "control-parity.json", parity)
                assert not any(parity.values()), "Disabled mechanisms changed baseline predictions"
        base = development["baseline"]["summary"]
        strong = development["plastic_lr4"]["summary"]
        families = {"a1": ["bias_lr4", "ln4_lr4", "ln4_bias_lr4"],
                    "queue": ["queue256_lr4", "queue256_raw_lr4"]}
        winners = {family: max(names, key=lambda n: development[n]["summary"]["corrupt_mean"])
                   for family, names in families.items()}
        decisions = {}
        for family, name in winners.items():
            summary = development[name]["summary"]
            clean_parity = development[name]["rows"]["clean"]["predictions"] == development["baseline"]["rows"]["clean"]["predictions"]
            gains = {"over_baseline": summary["corrupt_mean"] - base["corrupt_mean"],
                     "over_lr4": summary["corrupt_mean"] - strong["corrupt_mean"],
                     "video": summary["video_mean"] - strong["video_mean"],
                     "audio": summary["audio_mean"] - strong["audio_mean"]}
            eligible = (gains["over_baseline"] >= .002 and gains["over_lr4"] >= .002 and
                        min(gains["video"], gains["audio"]) >= -.002 and clean_parity)
            if family == "queue":
                gains["over_scale_control"] = summary["corrupt_mean"] - development["div_quarter_lr4"]["summary"]["corrupt_mean"]
                eligible = eligible and gains["over_scale_control"] >= .001
            decisions[name] = {"family": family, "gains": gains, "development_eligible": eligible}
        trial.evaluation.write_json(run / "development-selection.json", {"winners": winners, "decisions": decisions})
        stress = {}
        for phase in ("stress_forward", "stress_reverse"):
            stress[phase] = {name: evaluate(phase, 1, name)
                             for name in ["baseline", "plastic_lr4", *winners.values()]}
        eligible = []
        for name, decision in decisions.items():
            late = []
            stable = True
            for phase, results in stress.items():
                s, ref = results[name]["summary"], results["plastic_lr4"]["summary"]
                delta = {side: s[side + "_late"] - ref[side + "_late"] for side in ("corrupt", "video", "audio")}
                decision[phase] = delta
                late.append(delta["corrupt"])
                stable = stable and delta["corrupt"] >= 0 and min(delta["video"], delta["audio"]) >= -.002
            decision["long_stream_pass"] = stable
            decision["mean_late_gain"] = sum(late) / len(late)
            if decision["development_eligible"] and stable:
                eligible.append(name)
        selected = sorted(eligible, key=lambda n: (decisions[n]["mean_late_gain"],
                                                   development[n]["summary"]["corrupt_mean"]), reverse=True)[:1]
        selection = {"frozen_utc": datetime.now(timezone.utc).isoformat(), "variants": selected,
                     "decisions": decisions, "method_sha256": hashes["experiments/dasp_roadmap.py"]}
        trial.evaluation.write_json(run / "selection.json", selection)
        print("SELECTION " + json.dumps(selection), flush=True)
        if selected:
            for seed in (1, 2, 3):
                for name in ["baseline", "plastic_lr4", *selected]:
                    evaluate("holdout", seed, name)
        assert all(trial.evaluation.digest(trial.ROOT / name) == sha for name, sha in hashes.items())
        status.update(state="complete", seconds=time.perf_counter()-started, selected=selected,
                      hashes_reverified=True, finished_utc=datetime.now(timezone.utc).isoformat())
        save()
        execute("summarize_ks50_roadmap.py", [str(run)], "summary")
        (run / "exit-code").write_text("0\n")
    except Exception:
        status.update(state="failed", error=traceback.format_exc(), seconds=time.perf_counter()-started)
        save()
        (run / "exit-code").write_text("1\n")
        raise


if __name__ == "__main__":
    main(sys.argv[1])
