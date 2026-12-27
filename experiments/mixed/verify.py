"""Check the published aggregate tables on CPU, without media, weights or raw predictions."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tools"))

import analyze
from compare import index
from protocol import ALPHAS, CONDITIONS, N, VERSION, Job, jobs, read_csv, read_json

ROOT = HERE.parents[1]
RESULTS = ROOT / "results/mixed_supplement"


def close(cell, value):
    assert abs(float(cell) - value) <= 5.01e-7, (cell, value)


def rows(name):
    return read_csv(RESULTS / f"{name}.csv")


def scores():
    schedule = {job.name: job for job in jobs()}
    records = rows("scores")
    counts = {}
    for r in records:
        j = schedule[r["run"]]
        assert (r["method"], r["condition"], r["phase"]) == (j.method, j.condition, j.arm)
        r["alpha"] = float(r["alpha"])
        for field in ("order", "samples", "correct"):
            r[field] = int(r[field])
        assert (r["order"], r["alpha"]) == (j.order, j.alpha)
        n, k = r["samples"], r["correct"]
        assert 0 <= k <= n
        close(r["top1"], 100 * k / n)
        key = (j.name, r["group"])
        assert key not in counts
        counts[key] = k, n
    for j in schedule.values():
        groups = {g: v for (run, g), v in counts.items() if run == j.name}
        assert groups["all"][1] == N[j.condition]
        assert groups["clean"][1] == (768 if j.condition == "sparse_GF" else 384)
        assert groups["both"][1] == (256 if j.condition == "sparse_GF" else 384)
        for i in (0, 1):
            if j.condition != "sparse_GF":
                assert groups["audio"][1] == groups["video"][1] == 384
                assert groups["single"][i] == groups["audio"][i] + groups["video"][i]
            assert groups["all"][i] == (
                groups["clean"][i] + groups["both"][i] + groups.get("single", (0, 0))[i]
            )
    assert len(counts) == 312
    with TemporaryDirectory() as tmp:
        analyze.ANA = Path(tmp)
        analyze.main_rows(records)
        analyze.pooled_tables(records)
        for name in ("summary", "pooled"):
            assert read_csv(analyze.ANA / f"{name}.csv") == rows(name), name
    return counts


def reproduction(counts):
    old = index(read_csv(ROOT / "results/mixed.csv"))
    for table in ("reproduction", "instrument_parity"):
        remaining = set(old)
        for r in rows(table):
            key = r["condition"], r["method"], r["group"]
            remaining.remove(key)
            n, baseline = old[key]
            k, observed_n = counts[Job(1, *key[:2]).name, key[2]]
            if table == "instrument_parity":
                baseline = k
            assert observed_n == n == int(r["samples"])
            assert (int(r["reference_correct"]), int(r["current_correct"])) == (baseline, k)
            assert int(r["correct_delta"]) == k - baseline
            close(r["reference_top1"], 100 * baseline / n)
            close(r["current_top1"], 100 * k / n)
            close(r["delta_pp"], 100 * (k - baseline) / n)
        assert not remaining


def pairs(counts):
    comparisons = rows("paired_differences") + rows("paired_pooled")
    assert len(comparisons) == 153
    for r in comparisons:
        scope = r.get("scope")
        conditions = (
            (r["condition"],)
            if not scope
            else CONDITIONS if scope == "all_streams" else CONDITIONS[1:]
        )
        total, n = 0, 0
        for o in (1, 2, 3):
            delta, size = 0, 0
            for c in conditions:
                if c == "sparse_GF" and r["group"] in ("single", "audio", "video"):
                    continue
                a, na = counts[Job(o, c, r["candidate"]).name, r["group"]]
                b, nb = counts[Job(o, c, r["control"]).name, r["group"]]
                assert na == nb
                delta += a - b
                size += na
            close(r[f"order{o}_pp"], 100 * delta / size)
            total += delta
            n += size
        assert int(r["observations"]) == n
        assert int(r["net_correct"]) == total == int(r["candidate_only"]) - int(r["control_only"])
        close(r["delta_pp"], 100 * total / n)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    counts = scores()
    reproduction(counts)
    pairs(counts)
    sweeps = rows("sensitivity")
    configs = {(c, a) for c in CONDITIONS[1:] for a in (*ALPHAS, 0.05)}
    assert len(sweeps) == len(configs)
    assert {(r["condition"], float(r["alpha"])) for r in sweeps} == configs
    for r in sweeps:
        j = Job(1, r["condition"], "sample", float(r["alpha"]))
        for group in ("all", "single", "both", "clean"):
            k, n = counts[j.name, group]
            close(r[group], 100 * k / n)
    audit = read_json(RESULTS / "audit.json")
    assert audit["complete"] and audit["commit"] == VERSION
    assert audit["verified_runs"] == len(jobs()) == 60
    assert audit["instrumented_exact"] == 44
    instances = Counter()
    for job in jobs():
        instances[job.arm] += counts[job.name, "all"][1]
    for arm, n in instances.items():
        assert audit["metrics"][arm + "_instances"] == n
    assert audit["metrics"]["instances"] == sum(instances.values()) == 83968
    print(
        "OK: 60 runs, 312 group scores, 44 reproduction rows, 153 paired differences, 8 sensitivity rows."
    )


if __name__ == "__main__":
    main()
