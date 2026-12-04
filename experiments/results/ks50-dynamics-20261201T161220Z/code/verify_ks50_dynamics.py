"""Validate completed second-round artifacts and record the final provenance."""
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(directory):
    run = Path(directory).resolve()
    root = Path(__file__).resolve().parents[1]
    cap = run / "feature-cap"
    statuses = [read(run / "status.json"), read(cap / "status.json"), read(run / "full-status.json")]
    directories = [run, cap]
    migration = run / "migration-check"
    if (migration / "status.json").exists():
        statuses.append(read(migration / "status.json"))
        directories.append(migration)
    for state in statuses:
        assert state["state"] == "complete"
        assert all(j["state"] == "complete" and j["exit_code"] == 0 for j in state["jobs"])
    hashes = {}
    for path in directories:
        for name, expected in read(path / "protocol.json")["hashes"].items():
            actual = digest(root / name)
            assert actual == expected, f"Changed input: {name}"
            hashes[name] = actual
    splits = read(run / "protocol.json")["splits"]
    expected_ids = {**splits, "full": splits["dev"] + splits["holdout"]}
    assert not (set(splits["dev"]) & set(splits["holdout"]))
    condition_names = {"video_gaussian", "audio_gaussian", "video_glass", "audio_traffic", "video_fog", "audio_rain", "clean"}
    payloads, reference_order, label_by_id = [], {}, {}
    for path in directories:
        for filename in sorted(path.glob("*.json")):
            if not re.match(r"^(?:dev|holdout|full)-[0-9]+-", filename.name):
                continue
            assert ".partial." not in filename.name, f"Incomplete result: {filename}"
            result = read(filename)
            assert result["complete"] and result["trainable_params"] == 1277952
            assert set(result["rows"]) == condition_names
            assert result["script_sha256"] == hashes["experiments/ks50_adaptation.py"]
            intervention = "experiments/ks50_feature_step.py" if path == cap else "experiments/ks50_dynamics.py"
            assert result["intervention_sha256"] == hashes[intervention]
            if path == cap:
                assert result["parent_intervention_sha256"] == hashes["experiments/ks50_dynamics.py"]
            for condition, row in result["rows"].items():
                n = row["n"]
                assert n == len(expected_ids[result["phase"]])
                assert len(row["ids"]) == len(set(row["ids"])) == n
                assert set(row["ids"]) == set(expected_ids[result["phase"]])
                assert len(row["labels"]) == len(row["predictions"]) == n
                assert all(isinstance(x, int) and 0 <= x < 50 for x in row["predictions"] + row["labels"])
                assert row["correct"] == sum(a == b for a, b in zip(row["labels"], row["predictions"]))
                key = (result["phase"], result["seed"], condition)
                order = (row["ids"], row["labels"])
                assert reference_order.setdefault(key, order) == order
                for video_id, label in zip(*order):
                    assert label_by_id.setdefault(video_id, label) == label
                if row["batches"]:
                    assert len(row["batches"]) == math.ceil(n / 64)
                    assert sum(b["n"] for b in row["batches"]) == n
                    if condition == "clean":
                        assert all(not b["updated"] and not b["routed"] for b in row["batches"])
                if path == cap and result["policy"]["cap"] is not None and condition != "clean":
                    assert all(math.isfinite(b["actual_feature_step"]) and
                               b["actual_feature_step"] <= result["policy"]["cap"] * 1.005 + 1e-5
                               for b in row["batches"])
            scores = [r["correct"] / r["n"] for c, r in result["rows"].items() if c != "clean"]
            assert abs(sum(scores) / 6 - result["summary"]["corrupt_mean"]) < 1e-12
            payloads.append(str(filename.relative_to(run)))
    assert len(payloads) == sum(len(s["jobs"]) for s in statuses)
    assert all(v == 0 for v in read(run / "baseline-parity.json").values())
    assert all(v == 0 for v in read(cap / "control-parity.json").values())
    probe = run / "probe-v2"
    assert read(probe / "probe-status.json")["state"] == "complete"
    for f in probe.glob("probe-*.json"):
        if f.name == "probe-status.json":
            continue
        data = read(f)
        assert all(row["prediction_mismatches"] == 0 for row in data["rows"].values())
    old = root / "logs/baseline-B-20261201T142133Z"
    original = read(run / "full-1-baseline.json")
    previous = read(old / "ks50_dasp_single5.json")["rows"]
    previous += read(old / "ks50_dasp_clean.json")["rows"]
    conditions = ["video_gaussian", "audio_gaussian", "video_glass", "audio_traffic", "video_fog", "audio_rain", "clean"]
    previous_deltas = {c: original["rows"][c]["correct"] - row["correct"] for c, row in zip(conditions, previous)}
    report = {"verified_utc": datetime.now(timezone.utc).isoformat(),
              "result_files": payloads, "condition_rows": 7 * len(payloads),
              "verified_hashes": hashes, "previous_full_baseline_correct_deltas": previous_deltas,
              "migration_comparison": read(migration / "comparison.json") if migration in directories else None,
              "checks": "All jobs complete; input hashes, split membership, prediction counts, labels, order, summaries, clean no-update, cap bounds, control parity, and valid-probe parity checked."}
    (run / "final-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(payloads), "condition_rows": report["condition_rows"],
                      "previous_full_baseline_correct_deltas": previous_deltas}))


if __name__ == "__main__":
    main(sys.argv[1])
