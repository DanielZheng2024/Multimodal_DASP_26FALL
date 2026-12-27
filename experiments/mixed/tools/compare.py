"""Validate all published rows against the stock run. Inputs are two unmodified CSVs."""
from argparse import ArgumentParser
from pathlib import Path
from protocol import PRIMARY, CONDITIONS, N, read_csv, output_csv, atomic
def index(rows):
    by_key={}
    for r in rows:
        key=(r["condition"],r["method"],r["group"])
        assert r["dataset"]=="vggsound" and int(r["seed"])==1 and key not in by_key
        n=int(r["samples"])
        k=int(r["correct"])
        assert 0<=k<=n and abs(float(r["top1"])-100*k/n)<5.01e-7, r
        by_key[key]=(n,k)
    assert len(by_key)==44
    for c in CONDITIONS:
        sizes={"clean":768,"both":256} if c=="sparse_GF" else {"clean":384,"single":768,"both":384}
        for m in PRIMARY:
            for g,n in sizes.items():assert by_key[c,m,g][0]==n
            assert by_key[c,m,"all"]==(N[c],sum(by_key[c,m,g][1] for g in sizes))
    return by_key

def compare(published,stock,out,prefix="reproduction"):
    original=index(read_csv(published))
    observed=index(read_csv(stock))
    diff=[]
    for (c,m,g),(n,k) in original.items():
        n2,k2=observed[c,m,g]
        assert n==n2
        diff.append(dict(condition=c,method=m,group=g,samples=n,reference_correct=k,
                         current_correct=k2,correct_delta=k2-k,reference_top1=round(100*k/n,6),
                         current_top1=round(100*k2/n,6),delta_pp=round(100*(k2-k)/n,6)))
    output_csv(out/(prefix+".csv"),diff)
    stats={}
    for label,rows in [("all_rows",diff),("overall",[r for r in diff if r["group"]=="all"])]:
        stats[label]={"rows":len(rows),"exact":sum(r["correct_delta"]==0 for r in rows),
            "max_abs_correct_delta":max(abs(r["correct_delta"]) for r in rows),
            "max_abs_pp":max(abs(r["delta_pp"]) for r in rows),
            "mean_abs_pp":sum(abs(r["delta_pp"]) for r in rows)/len(rows)}
    atomic(out/(prefix+".json"),stats)
    print(stats)
    for r in diff:
        if r["correct_delta"]:
            print(r["condition"],r["method"],r["group"],r["correct_delta"],r["delta_pp"])
    return stats

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("published",type=Path)
    p.add_argument("observed",type=Path)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    compare(args.published, args.observed, args.folder)
