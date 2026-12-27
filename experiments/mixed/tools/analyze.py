"""Derive tables from audited raw predictions. Uses Python 3.12 and numpy for paired intervals."""

from collections import Counter, defaultdict
from itertools import chain
from statistics import mean, stdev
import numpy as np

from audit import (
    ANA,
    STATES,
    accuracy,
    check_jobs,
    groups,
    hits,
    truth,
    video_id,
)
from protocol import ALPHAS, CONDITIONS, ORDERS, PRIMARY, Job, output_csv


def get(db, o, c, m, alpha=0.05):
    return db[Job(o, c, m, alpha).name]


def main_rows(scores):
    agg = defaultdict(list)
    for r in scores:
        if r["alpha"] == 0.05:
            agg[r["condition"], r["group"], r["method"]].append(r)
    out = []
    for (condition, group, m), rs in agg.items():
        rows = sorted(rs, key=lambda r: r["order"])
        assert [r["order"] for r in rows] == ([1] if m == "source" else [1, 2, 3])
        values = [100 * r["correct"] / r["samples"] for r in rows]
        out.append(
            dict(
                condition=condition,
                group=group,
                method=m,
                clips=rs[0]["samples"],
                orders=len(rs),
                mean_top1=round(mean(values), 6),
                sd_top1=round(stdev(values), 6) if len(values) > 1 else "",
                **{
                    "order" + str(j + 1): round(values[j], 6) if j < len(values) else ""
                    for j in range(3)
                },
            )
        )
    output_csv(ANA / "summary.csv", out)
    return out


def detector_tables(db):
    counts = []
    cells = []
    decisions = []
    strengths = []
    examples = []
    for c in CONDITIONS:
        data = [get(db, o, c, "sample") for o in ORDERS]
        for label, d in [("all_orders", data), *((j["order"], [j]) for j in data)]:
            yt = list(chain.from_iterable(truth(j) for j in d))
            aa = list(chain.from_iterable(j["audio"] for j in d))
            vv = list(chain.from_iterable(j["video"] for j in d))
            bs = [b for j in d for b in j["batches"]]
            decisions.append(
                dict(
                    condition=c,
                    order=label,
                    batches=len(bs),
                    original_both=sum(b["initial"] == "both" for b in bs),
                    promoted=sum(b["initial"] != "both" and b["route"] == "both" for b in bs),
                    final_both=sum(b["route"] == "both" for b in bs),
                    audio_only=sum(b["route"] == "a" for b in bs),
                    video_only=sum(b["route"] == "v" for b in bs),
                    bypass=sum(b["route"] is None for b in bs),
                    steps=sum(b["steps"] for b in bs),
                    raw_marked=sum(f != 0 for b in bs for f in b["flags"]),
                    actual_selected=sum(f != 0 for b in bs for f in b["used"]),
                )
            )
            for flag in ("flags", "used"):
                xt = [x for b in bs for x in b[flag]]
                assert len(xt) == len(yt)
                cm = Counter(zip(yt, xt))
                for a in range(4):
                    cells.append(
                        dict(
                            condition=c,
                            order=label,
                            stage=flag,
                            truth=STATES[a],
                            **{f"pred_{STATES[b]}": cm[a, b] for b in range(4)},
                        )
                    )
                support = [j for j in range(4) if yt.count(j)]
                f1 = {j: 200 * cm[j, j] / (yt.count(j) + xt.count(j)) for j in support}
                metrics = dict(
                    condition=c,
                    order=label,
                    stage=flag,
                    instances=len(xt),
                    supported_states=len(support),
                    matched_state=accuracy(sum(cm[i, i] for i in range(4)), len(xt)),
                    macro_f1_supported=round(mean(f1.values()), 6),
                    clean_n=yt.count(0),
                    clean_any_false=yt.count(0) - cm[0, 0],
                    clean_any_fpr=accuracy(yt.count(0) - cm[0, 0], yt.count(0)),
                    both_n=yt.count(3),
                    both_caught=cm[3, 3],
                    both_recall=accuracy(cm[3, 3], yt.count(3)),
                )
                for side, bit, sev in (("audio", 1, aa), ("video", 2, vv)):
                    pred = sum(bool(x & bit) for x in xt)
                    pos = sum(bool(y & bit) for y in yt)
                    tp = sum(bool(y & x & bit) for y, x in zip(yt, xt))
                    metrics.update(
                        {
                            side + "_precision": accuracy(tp, pred),
                            side + "_recall": accuracy(tp, pos),
                            side + "_f1": accuracy(2 * tp, pred + pos),
                            side + "_fpr": accuracy(pred - tp, len(xt) - pos),
                        }
                    )
                    for strength in (0, 1, 5):
                        active = sum(bool(x & bit) for x, s in zip(xt, sev) if s == strength)
                        if sev.count(strength):
                            strengths.append(
                                dict(
                                    condition=c,
                                    order=label,
                                    stage=flag,
                                    modality=side,
                                    severity=strength,
                                    n=sev.count(strength),
                                    flagged=active,
                                    rate=accuracy(active, sev.count(strength)),
                                    metric="FPR" if not strength else "Recall",
                                )
                            )
                counts.append(metrics)
        for d in data:
            clip = get(db, d["order"], c, "clip")
            oracle = get(db, d["order"], c, "oracle") if c != "sparse_GF" else None
            for i, (y, s, k) in enumerate(zip(truth(d), hits(d), hits(clip))):
                b = d["batches"][i // 64]
                examples.append(
                    dict(
                        condition=c,
                        order=d["order"],
                        clip=d["clip"][i],
                        batch=i // 64,
                        audio=d["audio"][i],
                        video=d["video"][i],
                        true_state=STATES[y],
                        initial=b["initial"] or "skip",
                        route=b["route"] or "skip",
                        rank_audio=b["rank_a"][i % 64],
                        rank_video=b["rank_v"][i % 64],
                        flags=STATES[b["flags"][i % 64]],
                        used=STATES[b["used"][i % 64]],
                        sample_correct=s,
                        clip_correct=k,
                        oracle_correct=(
                            int(oracle["pred"][i] == oracle["true_class"][i]) if oracle else ""
                        ),
                    )
                )
    output_csv(ANA / "detector.csv", counts)
    output_csv(ANA / "confusion.csv", cells)
    output_csv(ANA / "detection_by_severity.csv", strengths)
    output_csv(ANA / "routes.csv", decisions)
    output_csv(ANA / "paired_clips.csv", examples)
    breakdown = []
    for c in CONDITIONS:
        for name in STATES:
            all_rows = [r for r in examples if r["condition"] == c and r["true_state"] == name]
            for flag in STATES:
                segment = [r for r in all_rows if r["used"] == flag]
                if not segment:
                    continue
                k = sum(r["clip_correct"] for r in segment)
                s = sum(r["sample_correct"] for r in segment)
                breakdown.append(
                    dict(
                        condition=c,
                        true_state=name,
                        used=flag,
                        scored=len(segment),
                        clip_correct=k,
                        sample_correct=s,
                        delta_correct=s - k,
                        sample_only=sum(r["sample_correct"] > r["clip_correct"] for r in segment),
                        clip_only=sum(r["sample_correct"] < r["clip_correct"] for r in segment),
                        oracle_correct=(
                            sum(r["oracle_correct"] for r in segment) if c != "sparse_GF" else ""
                        ),
                    )
                )
    output_csv(ANA / "mask_breakdown.csv", breakdown)


def cluster_interval(strata):
    """Keep every observed result for each video together, including GF and TG.
    Resample the two clip lists separately, holding their relative score counts fixed.
    """
    rng = np.random.default_rng(20261227)
    est = np.zeros(5000, dtype=np.float64)
    n = 0
    count = 0
    covered = set()
    for s in sorted(strata):
        by_video = strata[s]
        assert covered.isdisjoint(by_video)
        covered.update(by_video)
        items = list(by_video.values())
        k = np.array([sum(x) for x in items], dtype=np.int32)
        weights = np.array([len(x) for x in items], dtype=np.int32)
        size = int(weights.sum())
        n += size
        count += int(k.sum())
        for start in range(0, len(est), 100):
            draw = rng.integers(0, len(k), size=(100, len(k)))
            est[start : start + 100] += size * k[draw].sum(1) / weights[draw].sum(1)
    lo, hi = np.quantile(est * 100 / n, [0.025, 0.975])
    return len(covered), n, count, float(lo), float(hi)


def paired_intervals(db):
    """Keep order-specific effects separate from the conditional video intervals."""
    rows, pooled_rows = [], []
    scopes = {c: (c,) for c in CONDITIONS}
    scopes.update(balanced_only=CONDITIONS[1:], all_streams=CONDITIONS)
    for scope, conditions in scopes.items():
        pairs = [
            ("whole", "batch"),
            ("clip", "whole"),
            ("sample", "clip"),
            ("sample", "batch"),
            ("sample", "dasp"),
        ]
        if "sparse_GF" not in conditions:
            pairs.append(("oracle", "sample"))
        for candidate, control in pairs:
            gaps = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            clips = defaultdict(set)
            by_order = defaultdict(lambda: defaultdict(list))
            for o in ORDERS:
                for c in conditions:
                    x = get(db, o, c, candidate)
                    y = get(db, o, c, control)
                    assert x["clip"] == y["clip"] and x["true_class"] == y["true_class"]
                    diff = [a - b for a, b in zip(hits(x), hits(y))]
                    for g, idx in groups(truth(x)).items():
                        for i in idx:
                            clip = x["clip"][i]
                            clips[g].add(clip)
                            by_order[g][o].append(diff[i])
                            gaps[g][c.split("_")[0]][video_id(clip)].append(diff[i])
            for g, strata in gaps.items():
                nv, n, total, lo, hi = cluster_interval(strata)
                vals = [by_order[g][o] for o in ORDERS]
                observed = [100 * sum(z) / len(z) for z in vals]
                assert len({len(z) for z in vals}) == 1
                assert n == sum(map(len, vals)) and total == sum(map(sum, vals))
                assert abs(total * 100 / n - mean(observed)) < 1e-8
                row = dict(
                    group=g,
                    candidate=candidate,
                    control=control,
                    unique_clips=len(clips[g]),
                    unique_videos=nv,
                    observations=n,
                    order_count=3,
                    delta_pp=round(mean(observed), 6),
                    lower95_pp=round(lo, 6),
                    upper95_pp=round(hi, 6),
                    orders_improved=sum(x > 0 for x in observed),
                    sd_across_orders_pp=round(stdev(observed), 6),
                    order1_pp=round(observed[0], 6),
                    order2_pp=round(observed[1], 6),
                    order3_pp=round(observed[2], 6),
                    net_correct=total,
                    candidate_only=sum(z.count(1) for z in vals),
                    control_only=sum(z.count(-1) for z in vals),
                )
                if len(conditions) == 1:
                    rows.append(dict(condition=scope, **row))
                else:
                    pooled_rows.append(dict(scope=scope, **row))
    output_csv(ANA / "paired_differences.csv", rows)
    output_csv(ANA / "paired_pooled.csv", pooled_rows)
    return rows


def sensitivity(db):
    out = []
    for c in CONDITIONS[1:]:
        ref = get(db, 1, c, "sample")
        base = next(r["top1"] for r in ref["stats"] if r["group"] == "all")
        for a in sorted([0.05, *ALPHAS]):
            x = get(db, 1, c, "sample", a)
            y = truth(x)
            b = x["batches"]
            xt = [f for row in b for f in row["flags"]]
            uses = [u for row in b for u in row["used"]]
            cm = Counter(zip(y, xt))
            assert all(y.count(n) for n in range(4))
            f1 = mean(200 * cm[n, n] / (y.count(n) + xt.count(n)) for n in range(4))
            acc = {r["group"]: r["top1"] for r in x["stats"]}
            out.append(
                dict(
                    condition=c,
                    order=1,
                    alpha=a,
                    **acc,
                    vs_default_pp=round(acc["all"] - base, 6),
                    raw_macro_f1=round(f1, 6),
                    raw_both_recall=accuracy(cm[3, 3], y.count(3)),
                    raw_clean_fpr=accuracy(y.count(0) - cm[0, 0], y.count(0)),
                    both_batches=sum(r["route"] == "both" for r in b),
                    marked=sum(z != 0 for z in xt),
                    active=sum(z != 0 for z in uses),
                    updates=x["updates"],
                )
            )
    output_csv(ANA / "sensitivity.csv", out)
    return out


def pooled_tables(results):
    rows = []
    for scope, cond in [("all_streams", CONDITIONS), ("balanced_only", CONDITIONS[1:])]:
        for method in ["source", "dasp", *PRIMARY] + (["oracle"] if len(cond) == 2 else []):
            for group in ["all", "clean", "single", "audio", "video", "both"]:
                subsets = [
                    r
                    for r in results
                    if r["condition"] in cond
                    and r["method"] == method
                    and r["group"] == group
                    and r["alpha"] == 0.05
                ]
                values = []
                for o in ORDERS if method != "source" else [1]:
                    rs = [r for r in subsets if r["order"] == o]
                    n = sum(r["samples"] for r in rs)
                    k = sum(r["correct"] for r in rs)
                    values.append((k, n, 100 * k / n))
                rows.append(
                    dict(
                        scope=scope,
                        method=method,
                        group=group,
                        orders=len(values),
                        scores_per_order=values[0][1],
                        total_correct=sum(v[0] for v in values),
                        mean_top1=round(mean(x[2] for x in values), 6),
                        sd_top1=round(stdev(x[2] for x in values), 6) if len(values) > 1 else "",
                    )
                )
    output_csv(ANA / "pooled.csv", rows)
    return rows


if __name__ == "__main__":
    db, scores = check_jobs()
    main_rows(scores)
    detector_tables(db)
    paired_intervals(db)
    sensitivity(db)
    pooled_tables(scores)
    print("Derived all analysis tables from archived raw predictions.")
