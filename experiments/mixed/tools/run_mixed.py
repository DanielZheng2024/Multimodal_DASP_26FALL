"""Instrumented replay and supplements for f5a68dc. The checked-in runtime stays untouched."""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import time

import torch
from torch.nn.functional import normalize
from torch.utils.data import default_collate

from protocol import (
    ARCHIVE,
    BATCH,
    N,
    SEED,
    VERSION,
    WEIGHTS,
    arrange,
    atomic,
    digest,
    jobs,
    output_csv,
    plan,
    read_json,
    signature,
    validate,
)
from compare import compare

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
OUT = ROOT / "outputs"
sys.path.insert(0, str(CODE))
import evaluate as ev
from methods.ours.dual import Dual
from methods.ours.routing import batch_route
from methods.dasp import redundancy


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class RecordingReference:
    """Record the stock detector output. Recompute its rank only for analysis and check equality."""

    def __init__(self, ref):
        self.ref = ref
        self.result = None
        self.ranks = None

    @torch.no_grad()
    def flags(self, embedding, alpha):
        self.result = self.ref.flags(embedding, alpha)
        with torch.autocast("cuda", enabled=False):
            x = normalize(embedding.float() - self.ref.center, dim=1)
            direction = normalize(x.sum(0) - x, dim=1)
            self.ranks = 1 + (self.ref.reference @ direction.T >= (x * direction).sum(1)).sum(0)
            assert torch.equal(
                self.result, self.ranks.float() / (1 + len(self.ref.reference)) <= alpha
            )
        return self.result


def bits(a, v):
    return (a.to(torch.int8) + 2 * v.to(torch.int8)).cpu().tolist()


class ObservedDual(Dual):
    oracle_masks = None

    def route(self, features):
        # First call the original router exactly as shipped.
        final, masks = super().route(features)
        cfg = self.config
        ra, rv = redundancy(features["a"].embedding, features["v"].embedding)
        base = batch_route(ra, rv, cfg["full_batch_thresholds"], cfg["delta"])
        rec = {"ra": ra, "rv": rv, "initial": base, "route": final}
        if self.reference is not None:
            a, v = self.reference["a"], self.reference["v"]
            rec.update(
                flags=bits(a.result, v.result), rank_a=a.ranks.tolist(), rank_v=v.ranks.tolist()
            )
        if self.oracle_masks is not None and final == "both":
            # Only the mask changes. The batch decision saw solely frozen features.
            masks = self.oracle_masks
        if masks is not None:
            assert final == "both"
            rec["used"] = bits(masks["a"], masks["v"])
        else:
            rec["used"] = [{None: 0, "a": 1, "v": 2, "both": 3}[final]] * BATCH
        self.record = rec
        return final, masks


def model_health(model):
    return [(name, tensor._version) for name, tensor in model.named_parameters()]


class MediaBank:
    """Store original fp32 inputs on CPU once per stream, before any model calls."""

    def __init__(self, cfg, model, pool, condition, pair, clips, refclips):
        self.condition = condition
        validate(clips, condition)
        assert len(refclips) == len(set(c.name for c in refclips)) == 1024
        assert not set(x.name for x in refclips) & set(x.name for x in clips)
        self.clips = clips
        self.by_name = {c.name: i for i, c in enumerate(clips)}
        data = ev.Media(ROOT / "data", "vggsound", cfg, clips, pair, False)
        refdata = ev.Media(ROOT / "data", "vggsound", cfg, refclips)
        self.refs = ev.fit_reference(model, ev.batches(refdata, BATCH, pool))
        assert all(len(f.reference) == 512 for f in self.refs.values())
        self.audio = torch.empty(len(clips), 1024, 128)
        self.video = torch.empty(len(clips), 3, 224, 224)
        for start in range(0, len(clips), BATCH):
            idx = range(start, start + BATCH)
            a, v, y = default_collate(list(pool.map(data.__getitem__, idx)))
            assert y.tolist() == [clips[i].label for i in idx]
            assert (
                a.dtype == v.dtype == torch.float32
                and torch.isfinite(a).all()
                and torch.isfinite(v).all()
            )
            self.audio[start : start + BATCH].copy_(a)
            self.video[start : start + BATCH].copy_(v)

        def sha(t):
            h = hashlib.sha256()
            h.update(memoryview(t.detach().cpu().contiguous().numpy()))
            return h.hexdigest()

        self.meta = dict(
            ordered_clips_sha256=signature(clips),
            reference_ids_sha256=signature(refclips),
            reference_embeddings_sha256={
                s: [sha(self.refs[s].center), sha(self.refs[s].reference)] for s in "av"
            },
            audio_sha256=sha(self.audio),
            video_sha256=sha(self.video),
        )

    def inputs(self, clips):
        idx = torch.tensor([self.by_name[c.name] for c in clips], dtype=torch.long)
        return self.audio.index_select(0, idx).cuda(), self.video.index_select(0, idx).cuda()


def run_job(job, cfg, model, rng, bank, scaler):
    clips = arrange(bank.clips, job.order)
    validate(clips, job.condition)
    cfg = dict(cfg, tail_probability=job.alpha)
    tag = job.method
    torch.set_rng_state(rng)
    if tag in ("source", "dasp"):
        predictor = ev.make_method(tag, model, cfg, scaler, None)
    else:
        refs = None if tag == "batch" else {s: RecordingReference(bank.refs[s]) for s in "av"}
        predictor = ObservedDual(model, cfg, scaler, "sample" if tag == "oracle" else tag, refs)
    steps = []
    if tag != "source":
        hook = predictor.optimizer.register_step_post_hook(lambda *args: steps.append(1))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    batches = []
    predictions = []
    targets = []
    top_ids = []
    for start in range(0, len(clips), BATCH):
        current = clips[start : start + BATCH]
        a, v = bank.inputs(current)
        if tag == "oracle":
            predictor.oracle_masks = {
                "a": torch.tensor([c.audio > 0 for c in current], device="cuda"),
                "v": torch.tensor([c.video > 0 for c in current], device="cuda"),
            }
        before = len(steps)
        scale = scaler.get_scale()
        logits = predictor(a, v)
        assert torch.isfinite(logits).all() and tuple(logits.shape) == (BATCH, 309)
        pred = logits.argmax(dim=1).cpu().tolist()
        y = [c.label for c in current]
        rec = {
            "batch": start // BATCH,
            "steps": len(steps) - before,
            "scale_before": scale,
            "scale_after": scaler.get_scale(),
            "correct": sum(p == l for p, l in zip(pred, y)),
        }
        if isinstance(predictor, ObservedDual):
            rec.update(predictor.record)
            if rec["route"] is not None:
                rec["external_lr"] = [predictor.external_groups[s]["lr"] for s in "av"]
        assert rec["steps"] in (0, 1)
        batches.append(rec)
        predictions.extend(pred)
        targets.extend(y)
        top_ids.extend(c.name for c in current)
        del a, v, logits
    torch.cuda.synchronize()
    if tag != "source":
        hook.remove()
    hits = [int(x == y) for x, y in zip(predictions, targets)]
    assert len(predictions) == len(top_ids) == len(set(top_ids)) == N[job.condition]
    stats = [
        dict(
            dataset="vggsound",
            method=job.method,
            seed=SEED,
            condition=job.condition,
            group=g,
            samples=n,
            correct=k,
            top1=acc,
        )
        for g, n, k, acc in ev.summarize(clips, hits, True)
    ]
    result = dict(
        complete=True,
        id=job.name,
        phase=job.arm,
        condition=job.condition,
        method=job.method,
        alpha=job.alpha,
        order=job.order,
        model_seed=SEED,
        seconds=time.perf_counter() - t0,
        max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        max_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        updates=len(steps),
        inputs=bank.meta,
        order_sha256=signature(clips),
        clip=top_ids,
        true_class=targets,
        pred=predictions,
        audio=[c.audio for c in clips],
        video=[c.video for c in clips],
        stats=stats,
        batches=batches,
        scaler_after=scaler.state_dict(),
    )
    if isinstance(predictor, ObservedDual):
        result["ln_calibrated"] = {s: t.calibrated for s, t in predictor.tails.items()}
        result["ln_lr"] = {s: t.group["lr"] for s, t in predictor.tails.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("replay", "supplement"), required=True)
    args = parser.parse_args()
    stage = args.stage
    assert not (OUT / (stage + "-complete.json")).exists(), "Completed runs are immutable."
    assert read_json(ROOT / "metadata" / "plan.json") == plan()
    assert digest(CODE / "results/mixed.csv") == ARCHIVE
    for line in (ROOT / "metadata" / "source.sha256").read_text(encoding="utf8").splitlines():
        sha, path = line.split("  ", 1)
        assert digest(CODE / path) == sha
    assert (OUT / "reproduction/exit-code").read_text().strip() == "0"
    assert read_json(OUT / "reproduction/reproduction.json")["all_rows"]["rows"] == 44
    if stage == "supplement":
        assert read_json(OUT / "replay-complete.json")["checks"]["all_rows"]["exact"] == 44
    assert torch.cuda.is_available()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    cfg = ev.load_config("vggsound")
    assert (cfg["batch_size"], cfg["amp_scale"], cfg["tail_probability"], cfg["count_limits"]) == (
        64,
        4096,
        0.05,
        [11, 9],
    )
    ckpt = ROOT / "ckpt" / cfg["checkpoint"]
    assert digest(ckpt) == WEIGHTS
    torch.manual_seed(SEED)
    model = ev.CAVMAE.load(ckpt, cfg["classes"])
    assert not any(p.requires_grad for p in model.parameters()) and not model.training
    rng = torch.get_rng_state()
    check = model_health(model)
    all_jobs = [j for j in jobs() if (j.arm == "replay") == (stage == "replay")]
    stagesha = {
        f.name: digest(f)
        for f in (Path(__file__), ROOT / "tools" / "protocol.py", ROOT / "tools" / "compare.py")
    }
    entry = dict(
        phase=stage,
        commit=VERSION,
        start=timestamp(),
        device=torch.cuda.get_device_name(0),
        torch=str(torch.__version__),
        tools=stagesha,
        planned=len(all_jobs),
    )
    print(entry, flush=True)
    status = OUT / (stage + "-status.json")

    def checkpoint(state):
        atomic(status, dict(entry, state=state, done=len(done), updated=timestamp(), runs=done))

    done = []
    checkpoint("running")
    seen = {}
    scalers = {}
    replicated = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c, pair, clips, refclips in ev.streams(cfg):
            print("Preparing", c, timestamp(), flush=True)
            bank = MediaBank(cfg, model, pool, c, pair, clips, refclips)
            if stage == "supplement":
                old = read_json(OUT / "raw" / ("o1_" + c + "_sample.json"))
                assert old["inputs"] == bank.meta, "Media or reference changed"
            for j in (job for job in all_jobs if job.condition == c):
                path = OUT / "raw" / (j.name + ".json")
                lane = (j.order, j.method, j.alpha)
                if lane not in scalers:
                    scalers[lane] = torch.amp.GradScaler("cuda", init_scale=cfg["amp_scale"])
                scaler = scalers[lane]
                if path.exists():
                    recorded = read_json(path)
                    assert (
                        recorded["complete"]
                        and recorded["tools"] == stagesha
                        and recorded["id"] == j.name
                        and recorded["inputs"] == bank.meta
                    )
                    scaler.load_state_dict(recorded["scaler_after"])
                else:
                    recorded = run_job(j, cfg, model, rng, bank, scaler)
                    recorded.update(tools=stagesha, finished=timestamp())
                    assert model_health(model) == check, "Frozen model changed"
                    atomic(path, recorded)
                group = (j.order, j.condition)
                assert seen.setdefault(group, recorded["order_sha256"]) == recorded["order_sha256"]
                score = next(x for x in recorded["stats"] if x["group"] == "all")
                done.append(
                    dict(
                        id=j.name,
                        sha256=digest(path),
                        seconds=recorded["seconds"],
                        peak_mib=recorded["max_allocated_mib"],
                        n=score["samples"],
                        correct=score["correct"],
                        updates=recorded["updates"],
                    )
                )
                print(
                    f"{len(done)}/{len(all_jobs)} {j.name} {score['correct']}/{score['samples']} "
                    f"{score['top1']:.3f}% steps={recorded['updates']} {recorded['seconds']:.2f}s",
                    flush=True,
                )
                if stage == "replay":
                    replicated.extend(recorded["stats"])
                checkpoint("running")
            del bank
    assert len(done) == len(all_jobs)
    checks = {}
    if stage == "replay":
        output_csv(OUT / "replay.csv", replicated)
        checks = compare(
            OUT / "reproduction" / "stock.csv", OUT / "replay.csv", OUT, "instrument_parity"
        )
        if checks["all_rows"]["exact"] != 44:
            checkpoint("parity_review")
            raise ValueError("Check instrumented parity before any supplemental runs")
    checkpoint("complete")
    end = dict(
        entry,
        finish=timestamp(),
        checks=checks,
        instances=sum(x["n"] for x in done),
        evaluated=len(done),
        runs=done,
    )
    atomic(OUT / (stage + "-complete.json"), end)
    print("COMPLETED", stage, end["evaluated"], end["instances"], end["finish"])


if __name__ == "__main__":
    main()
