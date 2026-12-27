"""Fixed mixed protocol. No model imports, so scheduling and verification also work offline."""
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import random

VERSION="f5a68dc49051739b086d75c40494ce2d2daa74d2"
WEIGHTS="39ae5324aa39c6e87868a914424706505c611d899a124235a2eaf4bde3804527"
ARCHIVE="d433d2c48f5ffc543f0bc6bb6d35930f720f6f32df36b88a83317d9222f1dd0c"
CONDITIONS=("sparse_GF","balanced_GF","balanced_TG")
PRIMARY=("batch","whole","clip","sample")
ALPHAS=(0.01,0.025,0.1)
BATCH=64
SEED=1
ORDERS=(1,2,3)
N={"sparse_GF":1024,"balanced_GF":1536,"balanced_TG":1536}
PATTERN={"sparse":{(0,0):48,(5,5):16},
         "balanced":{(0,0):16,(1,0):8,(5,0):8,(0,1):8,(0,5):8,
                     (1,1):4,(1,5):4,(5,1):4,(5,5):4}}
def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def atomic(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf8")
    temp.replace(path)
def output_csv(path, rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    with tmp.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
def read_csv(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))
def stream_key(name):return name.split("_")[0]

@dataclass(frozen=True)
class Job:
    order: int
    condition: str
    method: str
    alpha: float = 0.05

    @property
    def name(self):
        tag="" if self.alpha==0.05 else "_alpha"+str(self.alpha)
        return f"o{self.order}_{self.condition}_{self.method}{tag}"

    @property
    def arm(self):
        if self.alpha!=0.05:return "sensitivity"
        if self.method=="oracle":return "oracle"
        if self.method in ("dasp","source"):return "baseline"
        return "replay" if self.order==1 else "order"

def jobs():
    js=[Job(o,c,m) for o in ORDERS for c in CONDITIONS for m in PRIMARY]
    js.extend(Job(o,c,"dasp") for o in ORDERS for c in CONDITIONS)
    js.extend(Job(1,c,"source") for c in CONDITIONS)
    js.extend(Job(o,c,"oracle") for o in ORDERS for c in CONDITIONS[1:])
    js.extend(Job(1,c,"sample",a) for a in ALPHAS for c in CONDITIONS[1:])
    assert len(js)==len({j.name for j in js})==60
    assert sum(N[j.condition] for j in js if j.arm!="replay")==67584
    return js

def arrange(clips, order):
    """Permute clips only within exact (audio severity, visual severity) strata.
    All assignments, group sizes and every batch's severity histogram are preserved.
    """
    assert order in ORDERS
    if order==1:return list(clips)
    rng=random.Random(order)
    strata=defaultdict(list)
    for i,c in enumerate(clips):strata[c.audio,c.video].append(i)
    new=list(clips)
    for key in sorted(strata):
        idx=strata[key]
        src=idx.copy()
        rng.shuffle(src)
        for dest,old in zip(idx,src):new[dest]=clips[old]
    return new

def validate(clips,condition):
    assert len(clips)==N[condition]==len({x.name for x in clips})
    for i in range(0,len(clips),BATCH):
        assert Counter((x.audio,x.video) for x in clips[i:i+BATCH])==PATTERN[stream_key(condition)]

def signature(clips):
    return hashlib.sha256("".join(
        f"{c.name},{c.label},{c.audio},{c.video}\n" for c in clips).encode()).hexdigest()

def plan():
    return dict(commit=VERSION, weights_sha256=WEIGHTS,original_csv_sha256=ARCHIVE,
        model_seed=SEED,order_seeds=[None,2,3],batch_size=BATCH,
        order_plan="Order 1 is the published CSV. For 2 and 3 shuffle identities within exact severity slots, preserving each clip's corruption and every batch histogram. Reuse the same permutation for both balanced streams.",
        selection="All conditions retained. Alpha .05 remains primary. Only order 1 for sensitivity. No test-set parameter selection.",
        baseline="Run Source once per stream and DASP per order. A method sees no labels. Score every example before updating. Fresh optimizer and adapters per condition.",
        oracle="Diagnostic only. Keep the predicted batch route. Replace both modality masks only on the both branch using known severity > 0. No class labels passed.",
        detection="Log raw flags and effective plastic masks separately. Detection evaluated on the named sample runs, one copy per condition and order.",
        groups="Top-1 by clean, single, audio-only, video-only and both. Overall weighted by scoring instances. Repeated orders are not independent videos.",
        extra="All 12 order-1 primary runs are re-instrumented for parity and raw outputs. An unmodified stock evaluation precedes this suite.",
        evaluations=[dict(id=j.name,arm=j.arm,samples=N[j.condition],**asdict(j)) for j in jobs()])

if __name__=="__main__":
    print(json.dumps(plan(),indent=2))
