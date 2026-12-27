"""CPU-only verification against archived source splits and raw GPU predictions."""

from collections import Counter
from pathlib import Path
from protocol import (
    ARCHIVE,
    BATCH,
    CONDITIONS,
    N,
    SEED,
    VERSION,
    arrange,
    atomic,
    digest,
    jobs,
    output_csv,
    plan,
    read_csv,
    read_json,
    signature,
    stream_key,
    validate,
)
from types import SimpleNamespace
from compare import index

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
CODE = ROOT / "code"
ANA = ROOT / "analysis"
STATES = ("clean", "audio", "video", "both")


def state(a, v):
    return int(a > 0) + 2 * int(v > 0)


def truth(x):
    return [state(a, v) for a, v in zip(x["audio"], x["video"])]


def accuracy(k, n):
    return round(100 * k / n, 6) if n else None


def hits(x):
    return [int(p == l) for p, l in zip(x["pred"], x["true_class"])]


def groups(t):
    return {
        "all": list(range(len(t))),
        "clean": [i for i, y in enumerate(t) if y == 0],
        "single": [i for i, y in enumerate(t) if y in (1, 2)],
        "audio": [i for i, y in enumerate(t) if y == 1],
        "video": [i for i, y in enumerate(t) if y == 2],
        "both": [i for i, y in enumerate(t) if y == 3],
    }


def raw(j):
    return read_json(OUT / "raw" / (j.name + ".json"))


def video_id(clip):
    key, start = clip.rsplit("_", 1)
    assert len(key) == 11 and start.isdigit()
    return key


def expected_records():
    splits = CODE / "datasets/splits"
    lookup = {r["clip"]: (int(r["label"]), r["split"]) for r in read_csv(splits / "vggsound.csv")}
    refs = read_csv(splits / "references.csv")
    test_ids = set()
    ref_ids = set()
    splits_checked = {}
    exp = {}
    for c in CONDITIONS:
        key = stream_key(c)
        clips = [
            SimpleNamespace(
                name=r["clip"],
                label=lookup[r["clip"]][0],
                audio=int(r["audio_severity"]),
                video=int(r["video_severity"]),
            )
            for r in read_csv(splits / (key + ".csv"))
        ]
        controls = [
            SimpleNamespace(name=r[key], label=lookup[r[key]][0], audio=0, video=0) for r in refs
        ]
        assert len(set(x.name for x in controls)) == len(controls) == 1024
        assert all(lookup[x.name][1] == "dev" for x in controls)
        assert all(lookup[x.name][1] == "pool" for x in clips)
        test_videos = {video_id(x.name) for x in clips}
        ref_videos = {video_id(x.name) for x in controls}
        assert test_videos.isdisjoint(ref_videos)
        splits_checked[c] = dict(
            test_clips=len(clips),
            test_videos=len(test_videos),
            reference_clips=len(controls),
            reference_videos=len(ref_videos),
            shared_videos=len(test_videos & ref_videos),
        )
        test_ids.update(x.name for x in clips)
        ref_ids.update(x.name for x in controls)
        base = Counter((x.name, x.audio, x.video) for x in clips)
        for order in (1, 2, 3):
            cur = arrange(clips, order)
            validate(cur, c)
            assert base == Counter((x.name, x.audio, x.video) for x in cur)
            exp[c, order] = (cur, signature(clips), signature(controls))
    assert (len(test_ids), len(ref_ids), len(test_ids & ref_ids)) == (2560, 1029, 0)
    tv = {video_id(x) for x in test_ids}
    rv = {video_id(x) for x in ref_ids}
    assert (len(tv), len(rv), len(tv & rv)) == (2556, 1024, 5)
    files = {r.split("  ")[1] for r in (ROOT / "metadata/media.sha256").read_text().splitlines()}
    ids = test_ids | ref_ids
    assert files == (
        {"audio_test/" + k + ".wav" for k in ids}
        | {"image_mulframe_test/frame_5/" + k + ".jpg" for k in ids}
    )
    for txt, l in [("media-verify.txt", 7178), ("source-verify.txt", 30)]:
        lines = (OUT / "reproduction" / txt).read_text().splitlines()
        assert len(lines) == l and all(x.endswith(": OK") for x in lines)
    return exp, splits_checked


def check_jobs():
    assert read_json(ROOT / "metadata/plan.json") == plan()
    assert digest(CODE / "results/mixed.csv") == ARCHIVE
    sources = (ROOT / "metadata/source.sha256").read_text().splitlines()
    assert len(sources) == 30
    for line in sources:
        sha, name = line.split("  ", 1)
        assert digest(CODE / name) == sha
    assert (OUT / "reproduction/exit-code").read_text().strip() == "0"
    known = index(read_csv(OUT / "reproduction/stock.csv"))
    assert index(read_csv(OUT / "replay.csv")) == known
    ref = index(read_csv(CODE / "results/mixed.csv"))
    expected, split_audit = expected_records()
    seen = {}
    logits = {}
    routing = {}
    bases = {}
    counts = Counter()
    summaries = []
    telemetry = []
    checkpoints = {}
    for stage in ("replay", "supplement"):
        done = read_json(OUT / (stage + "-complete.json"))
        assert done["commit"] == VERSION and done["evaluated"] == done["planned"] == len(
            done["runs"]
        )
        checkpoints.update({r["id"]: r["sha256"] for r in done["runs"]})
    assert (
        {f.stem for f in (OUT / "raw").glob("*.json")}
        == set(checkpoints)
        == {j.name for j in jobs()}
    )
    for job in jobs():
        name = job.name
        file = OUT / "raw" / (name + ".json")
        assert digest(file) == checkpoints[name]
        data = read_json(file)
        for fn, sha in data["tools"].items():
            assert digest(ROOT / "tools" / fn) == sha
        c, m, o = job.condition, job.method, job.order
        assert data["complete"] and data["model_seed"] == SEED
        assert (data["id"], data["condition"], data["method"], data["order"], data["alpha"]) == (
            name,
            c,
            m,
            o,
            job.alpha,
        )
        assert data["inputs"] == seen.setdefault(c, data["inputs"])
        clips, orig, refsig = expected[c, o]
        assert (
            signature(clips) == data["order_sha256"]
            and orig == data["inputs"]["ordered_clips_sha256"]
        )
        assert refsig == data["inputs"]["reference_ids_sha256"]
        assert data["clip"] == [x.name for x in clips]
        assert data["audio"] == [x.audio for x in clips] and data["video"] == [
            x.video for x in clips
        ]
        assert data["true_class"] == [x.label for x in clips]
        assert len(data["pred"]) == len(clips) == N[c] and all(0 <= p < 309 for p in data["pred"])
        assert len(data["batches"]) == N[c] // BATCH
        h = hits(data)
        y = truth(data)
        assert sum(b["steps"] for b in data["batches"]) == data["updates"]
        counts[job.arm + "_jobs"] += 1
        counts[job.arm + "_instances"] += len(clips)
        counts["instances"] += len(clips)
        counts["batches"] += len(data["batches"])
        counts["steps"] += data["updates"]
        for i, b in enumerate(data["batches"]):
            sl = slice(BATCH * i, BATCH * (i + 1))
            assert b["batch"] == i and b["correct"] == sum(h[sl])
            assert b["steps"] in (0, 1)
            overflow = int(b["scale_after"] < b["scale_before"])
            counts["overflows"] += overflow
            if m == "source":
                assert not b["steps"]
            if m in ("dasp", "source"):
                continue
            ra, rv = b["ra"], b["rv"]
            detected_a = ra >= 0.2147007018327713
            detected_v = rv >= 0.24494374096393584
            rule = (
                "both"
                if detected_a and detected_v
                else (
                    "a"
                    if detected_a
                    else (
                        "v"
                        if detected_v
                        else None if abs(ra - rv) <= 0.05 else ("a" if ra > rv else "v")
                    )
                )
            )
            assert b["initial"] == rule
            assert (ra, rv) == bases.setdefault((o, c, i), (ra, rv))
            target = rule
            if m != "batch":
                ranks = b["rank_a"], b["rank_v"]
                assert all(len(x) == 64 and min(x) >= 1 and max(x) <= 513 for x in ranks)
                assert ranks == routing.setdefault((o, c, i), ranks)
                flags = [state(a / 513 <= job.alpha, v / 513 <= job.alpha) for a, v in zip(*ranks)]
                assert b["flags"] == flags
                if sum(bool(x & 1) for x in flags) > 11 and sum(bool(x & 2) for x in flags) > 9:
                    target = "both"
                counts["flagged_batches_checked"] += 1
            assert b["route"] == target
            used = [{None: 0, "a": 1, "v": 2, "both": 3}[target]] * 64
            if target == "both":
                if m == "oracle":
                    used = y[sl]
                if m == "sample":
                    used = flags
                if m == "clip":
                    used = [3 if f else 0 for f in flags]
            assert used == b["used"]
            if target is not None:
                assert b["external_lr"] == (
                    [0.0004, 0.0001] if target == "both" else [0.0001, 0.0001]
                )
            assert b["steps"] + overflow == int(sum(x != 0 for x in used) >= 2)
            counts["masks_checked"] += len(used)
        bygroup = groups(y)
        for g, indices in bygroup.items():
            if not indices:
                continue
            k = sum(h[i] for i in indices)
            n = len(indices)
            sm = dict(
                run=name,
                phase=job.arm,
                order=o,
                condition=c,
                method=m,
                alpha=job.alpha,
                group=g,
                samples=n,
                correct=k,
                top1=accuracy(k, n),
            )
            summaries.append(sm)
            if g in ("audio", "video"):
                continue
            stored = next(r for r in data["stats"] if r["group"] == g)
            assert (n, k, accuracy(k, n)) == (stored["samples"], stored["correct"], stored["top1"])
            if job.arm == "replay":
                assert known[c, m, g] == (n, k)
        telemetry.append(
            dict(
                run=name,
                updates=data["updates"],
                seconds=round(data["seconds"], 3),
                gpu_allocated_mib=round(data["max_allocated_mib"], 2),
                gpu_reserved_mib=round(data["max_reserved_mib"], 2),
                overflows=sum(int(b["scale_after"] < b["scale_before"]) for b in data["batches"]),
            )
        )
        logits[name] = data
    assert counts["instances"] == 83968 and counts["batches"] == 1312
    assert counts["instances"] - counts["replay_instances"] == 67584
    output_csv(ANA / "scores.csv", summaries)
    output_csv(ANA / "timings.csv", telemetry)
    audit = dict(
        complete=True,
        commit=VERSION,
        verified_runs=len(logits),
        original_csv_exact=sum(known[k] == ref[k] for k in known),
        original_csv_rows=44,
        instrumented_exact=len(known),
        input_files=7178,
        unique_scored_clips=2560,
        unique_scored_videos=2556,
        unique_clean_reference_clips=1029,
        unique_clean_reference_videos=1024,
        shared_videos_across_different_splits_only=5,
        paired_split_checks=split_audit,
        all_orders_use_shared_frozen_inputs=True,
        oracle_restricted_to_both_route=True,
        metrics=counts,
    )
    atomic(ANA / "audit.json", audit)
    print(audit)
    return logits, summaries


if __name__ == "__main__":
    check_jobs()
