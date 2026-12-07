"""Evaluation and stream diagnostics for the revised P1/P2/P3 matrix."""
import argparse
import gc
import json
import logging
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import ks50_adaptation as evaluation
from dasp_next import VARIANTS, NextDASP
from methods.dasp import DASP
from models.model import get_model

CONDITIONS = evaluation.original.CONDITIONS
GROUPS = {"video": ["video_gaussian", "video_glass", "video_fog"],
          "audio": ["audio_gaussian", "audio_traffic", "audio_rain"]}


def setup():
    os.chdir(ROOT)
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("datasets.AudiosetDataset").addHandler(evaluation.RejectMediaFallback())


def make_model(seed, variant):
    cfg = evaluation.cfg.clone()
    cfg.merge_from_file(str(evaluation.original.CONFIG))
    cfg.TEST.NUM_WORKERS = 4
    cfg.OPTIM.STEPS = 1
    cfg.RNG_SEED = seed
    cfg.freeze()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = cfg.CUDNN.BENCHMARK
    assert torch.cuda.is_available()
    backbone = get_model(cfg, 50, "cuda")
    model = DASP(cfg, backbone, 50) if variant == "baseline" else NextDASP(cfg, backbone, VARIANTS[variant])
    return cfg, model.cuda().eval()


def make_loader(cfg, key, phase="dev", seed=1):
    ids = set(evaluation.original.video_split()[phase])
    condition = CONDITIONS[key]
    loader = evaluation.get_test_loader(
        setting="reset_each_shift", adaptation="dasp", dataset_name="ks50",
        data_root_dir=cfg.DATA_DIR, domain_name=condition,
        domain_names_all=list(CONDITIONS.values()), severity=5 if condition else 0,
        num_examples=-1, rng_seed=seed, batch_size=64, workers=4)
    loader.dataset.samples = [s for s in loader.dataset.samples if s["video_id"] in ids]
    order = [s["video_id"] for s in loader.dataset.samples]
    assert len(order) == len(ids) and set(order) == ids
    return loader, order


def summarize(rows):
    result = {}
    for side, keys in {**GROUPS, "corrupt": list(GROUPS["video"] + GROUPS["audio"])}.items():
        result[side + "_mean"] = float(np.mean([rows[k]["correct"] / rows[k]["n"] for k in keys]))
        for segment in ("early", "late"):
            batches = [b for k in keys for b in rows[k]["batches"]
                       if (b["stream_batch"] < 8) == (segment == "early")]
            count = sum(b["n"] for b in batches)
            result[side + "_" + segment] = sum(b["correct"] for b in batches) / count if count else None
    result["clean"] = rows["clean"]["correct"] / rows["clean"]["n"] if "clean" in rows else None
    result["seconds"] = sum(r["seconds"] for r in rows.values())
    result["peak_MiB"] = max(r["peak_MiB"] for r in rows.values())
    result["optimizer_steps"] = sum(b["optimizer_steps"] for r in rows.values() for b in r["batches"])
    return result


def evaluate(phase, seed, variant, run):
    out = run / f"{phase}-{seed}-{variant}.json"
    assert not out.exists() and not out.with_suffix(".partial.json").exists(), out
    if phase == "holdout":
        selection = json.loads((run / "selection.json").read_text())
        assert variant in selection["variants"] + ["baseline", "plastic_lr4"]
        assert selection["method_sha256"] == evaluation.digest(ROOT / "experiments/dasp_next.py")
    cfg, model = make_model(seed, variant)
    initial = {name: p.detach().clone() for name, p in model.model.named_parameters() if p.requires_grad}
    step_counter = [0]
    def record_step(*_):
        step_counter[0] += 1
    hook = model.optimizer.register_step_post_hook(record_step)
    rows = {}
    if phase.startswith("stress"):
        sequences = [list(v) for v in GROUPS.values()]
        if phase == "stress_reverse":
            sequences = [list(reversed(v)) for v in sequences]
        split = "dev"
    else:
        sequences = [[key] for key in CONDITIONS]
        split = phase
    for sequence in sequences:
        model.reset()
        stream_batch = 0
        for name, p in model.model.named_parameters():
            if name in initial:
                assert torch.equal(p, initial[name]), f"Reset failed: {name}"
        for key in sequence:
            loader, order = make_loader(cfg, key, split, seed)
            predictions, labels_list, batches = [], [], []
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            for audio, video, labels in loader:
                before = step_counter[0]
                logits = model((audio.cuda(), video.cuda()))
                assert logits.shape == (len(labels), 50) and torch.isfinite(logits).all()
                predicted = logits.argmax(1).cpu()
                predictions.extend(predicted.tolist())
                labels_list.extend(labels.tolist())
                detail = dict(getattr(model, "last", {}))
                detail.update(n=len(labels), correct=int(predicted.eq(labels).sum()),
                              stream_batch=stream_batch, optimizer_steps=step_counter[0] - before)
                if detail.get("routed"):
                    assert detail["optimizer_steps"] == detail.get("expected_optimizer_steps", 1), "AMP skipped the planned update"
                batches.append(detail)
                stream_batch += 1
            torch.cuda.synchronize()
            rows[key] = {"ids": order, "labels": labels_list, "predictions": predictions,
                         "n": len(order), "correct": sum(a == b for a, b in zip(predictions, labels_list)),
                         "batches": batches, "seconds": time.perf_counter() - start,
                         "peak_MiB": torch.cuda.max_memory_allocated() / 2**20}
            assert len(predictions) == len(order)
            if key == "clean":
                assert not any(b["optimizer_steps"] for b in batches)
                for name, p in model.model.named_parameters():
                    if name in initial:
                        assert torch.equal(p, initial[name]), name
            payload = {"phase": phase, "seed": seed, "variant": variant, "policy": VARIANTS[variant],
                       "trainable_params": model.num_trainable_params, "rows": rows,
                       "method_sha256": evaluation.digest(ROOT / "experiments/dasp_next.py"),
                       "evaluator_sha256": evaluation.digest(__file__)}
            evaluation.write_json(out.with_suffix(".partial.json"), payload)
            print("RESULT " + json.dumps({"phase": phase, "variant": variant, "condition": key,
                  **{k: rows[key][k] for k in ("n", "correct", "seconds", "peak_MiB")}}), flush=True)
    payload.update(complete=True, summary=summarize(rows))
    evaluation.write_json(out, payload)
    out.with_suffix(".partial.json").unlink()
    hook.remove()
    del model, initial
    gc.collect()
    torch.cuda.empty_cache()
    print("COMPLETE " + json.dumps(payload["summary"]), flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "stress_forward", "stress_reverse", "holdout"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    setup()
    evaluate(args.phase, args.seed, args.variant, args.run_dir.resolve())
