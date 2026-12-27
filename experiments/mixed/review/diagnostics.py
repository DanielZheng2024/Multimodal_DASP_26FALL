"""Small descriptive decompositions. Positions, severities and decisions are already logged.
No re-estimation of parameters and no additional model calls.
"""
from collections import defaultdict
from pathlib import Path
import json
import csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COND = ("sparse_GF", "balanced_GF", "balanced_TG")


def raw(c, o, m):
    return json.loads((ROOT / "outputs/raw" / f"o{o}_{c}_{m}.json").read_text(encoding="utf8"))


def save(file, rows):
    with (HERE / file).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def compare():
    rows = []
    for c in COND:
        source = raw(c, 1, "source")
        ref = dict(zip(source["clip"], source["pred"]))
        for o in (1, 2, 3):
            by = {m: raw(c, o, m) for m in ("dasp", "batch", "whole", "clip", "sample")}
            ids = by["sample"]["clip"]
            by["source"] = dict(clip=ids, pred=[ref[k] for k in ids])
            target = by["sample"]["true_class"]
            for m, b in (("dasp", "source"), ("batch", "source"), ("whole", "batch"),
                         ("clip", "whole"), ("sample", "clip")):
                x, y = by[m], by[b]
                assert x["clip"] == y["clip"] == ids
                match = list(zip(x["pred"], y["pred"], target))
                first = sum(p == t and q != t for p, q, t in match)
                second = sum(p != t and q == t for p, q, t in match)
                mx = [m for z in x["batches"] for m in z.get("used", [])]
                my = [m for z in y.get("batches", []) for m in z.get("used", [])]
                same_mask = bool(mx and my)
                rows.append(dict(
                    condition=c, order=o, candidate=m, control=b, n=len(ids),
                    candidate_updates=x["updates"], control_updates=y.get("updates", 0),
                    changed_class=sum(p != q for p, q, t in match),
                    changed_correctness=first + second, candidate_only=first, control_only=second,
                    net_correct=first - second, delta_pp=round(100 * (first - second) / len(ids), 6),
                    different_plastic_selection=sum(p != q for p, q in zip(mx, my)) if same_mask else "",
                    different_active_clip=sum(bool(p) != bool(q) for p, q in zip(mx, my)) if same_mask else "",
                ))
    save("paired_predictions.csv", rows)


def breakdown():
    with (ROOT / "analysis/paired_clips.csv").open(encoding="utf8", newline="") as f:
        examples=list(csv.DictReader(f))
    assert len(examples)==12288
    part = defaultdict(list)
    for r in examples:
        for state in ("all", r["used"]):
            part[r["condition"], int(r["audio"]), int(r["video"]), state].append(r)
    rows=[]
    for (c, a, v, state), group in sorted(part.items()):
        k = sum(int(r["clip_correct"]) for r in group)
        s = sum(int(r["sample_correct"]) for r in group)
        oracle = sum(int(r["oracle_correct"]) for r in group) if c!="sparse_GF" else None
        wins = sum(int(r["sample_correct"]) > int(r["clip_correct"]) for r in group)
        losses = sum(int(r["sample_correct"]) < int(r["clip_correct"]) for r in group)
        assert wins - losses == s - k
        rows.append(dict(condition=c, audio_severity=a, video_severity=v, sample_used=state,
            scored=len(group), unique_clips=len(set(r["clip"] for r in group)),
            clip_correct=k, sample_correct=s, oracle_correct=oracle,
            sample_only=wins, clip_only=losses, net_correct=s-k,
            sample_vs_clip_pp=round(100*(s-k)/len(group),6),
            oracle_vs_sample_correct=oracle-s if oracle is not None else ""))
    assert sum(r["scored"] for r in rows if r["sample_used"]=="all")==12288
    save("severity_deltas.csv", rows)


if __name__ == "__main__":
    compare()
    breakdown()
