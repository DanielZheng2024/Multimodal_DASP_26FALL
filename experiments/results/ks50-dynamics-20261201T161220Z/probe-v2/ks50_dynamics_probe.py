"""Development-only analysis of loss gradients and feature-space update size.

Label-based CE gradients are diagnostic references only. autograd.grad never
populates parameter .grad; the optimizer uses the original unlabeled DASP loss.
Prediction parity against the previous run is required before interpreting it.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import ks50_adaptation as old


def cosine(a, b):
    denom = float(a.norm() * b.norm())
    return float(torch.dot(a, b)) / denom if denom > 1e-20 else None


@torch.no_grad()
def residuals(model, tokens, gate):
    values = {}
    for side, z in zip(("a", "v"), tokens):
        stable = getattr(model.model, "internal_adapter_" + side)(z)
        if side == gate:
            correction = getattr(model.model, "external_adapter_" + side)(z + stable)
        else:
            correction = stable
        values[side] = correction.float()
    return values


def main(args):
    os.chdir(ROOT)
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("datasets.AudiosetDataset").addHandler(old.RejectMediaFallback())
    settings, model = old.settings_and_model(1, args.variant)
    ids = set(old.original.video_split()["dev"])
    previous = json.loads((args.previous / f"dev-1-{args.variant}.json").read_text())
    cache = {}
    encode = model.model.module.forward_encoder
    decode = model.model.module.forward_decoder

    def capture_encoder(*a, **kw):
        output = encode(*a, **kw)
        cache["tokens"] = output
        return output

    def capture_decoder(x):
        output = decode(x)
        cache["decoders"].append((x, output))
        return output

    model.model.module.forward_encoder = capture_encoder
    model.model.module.forward_decoder = capture_decoder
    named = [(n, p) for n, p in model.model.named_parameters() if p.requires_grad]
    parameters = [p for _, p in named]

    def gradient(loss):
        # Components can have larger gradients than their cancelling sum. A
        # fixed modest scale avoids diagnostic FP16 overflow; the real update
        # below still uses the original GradScaler unchanged.
        scale = 128.0
        gs = torch.autograd.grad(loss.float() * scale, parameters,
                                 retain_graph=True, allow_unused=True)
        assert all(p.grad is None for p in parameters), "Probe contaminated optimizer gradients"
        vector = torch.cat([(g.detach().float() / scale if g is not None else torch.zeros_like(p))
                            .reshape(-1) for g, p in zip(gs, parameters)])
        assert torch.isfinite(vector).all(), "Nonfinite diagnostic gradient"
        return vector

    output = {"variant": args.variant, "seed": 1, "phase": "dev", "rows": {},
              "scope": "full development stream" if args.variant == "baseline" else "first batch per condition, reset independently",
              "label_usage": "CE gradients are diagnostic only; original unlabeled loss drives every optimizer step",
              "script_sha256": old.digest(__file__)}
    for key, condition in old.original.CONDITIONS.items():
        model.reset()
        loader = old.get_test_loader(setting="reset_each_shift", adaptation="dasp", dataset_name="ks50",
            data_root_dir=settings.DATA_DIR, domain_name=condition,
            domain_names_all=list(old.original.CONDITIONS.values()), severity=5 if condition else 0,
            num_examples=-1, rng_seed=1, batch_size=64, workers=4)
        loader.dataset.samples = [r for r in loader.dataset.samples if r["video_id"] in ids]
        order = [r["video_id"] for r in loader.dataset.samples]
        predictions, labels_all, batches = [], [], []
        for audio, video, labels in loader:
            cache["decoders"] = []
            with torch.amp.autocast("cuda"):
                logits, total, routed = model.loss_calculation((audio.cuda(), video.cuda()))
                entropy = model.softmax_entropy(logits).mean()
                prob = logits.softmax(1).clamp(1e-7, 1-1e-7)
                mean_prob = prob.mean(0)
                diversity = (mean_prob * mean_prob.log()).sum()
                if routed:
                    assert len(cache["decoders"]) == 4
                    q_input, q_logits = cache["decoders"][-3]
                    _, adapted_logits = cache["decoders"][-2]
                    kl = F.kl_div(F.log_softmax(adapted_logits, dim=1),
                                  F.softmax(q_logits, dim=1), reduction="batchmean")
                    gate = "a" if q_input.shape[1] == cache["tokens"][1].shape[1] else "v"
                    assert q_input.shape[1] in {196, 512}
                else:
                    assert len(cache["decoders"]) == 2
            predictions.extend(logits.argmax(1).cpu().tolist())
            labels_all.extend(labels.tolist())
            batch = {"n": len(labels), "routed": routed,
                     "correct": int((logits.argmax(1).cpu() == labels).sum())}
            if routed:
                oracle = F.cross_entropy(logits.float(), labels.cuda())
                ge = gradient(entropy) * model.lambda_ent
                gd = gradient(diversity)
                gk = gradient(kl) * model.lambda_kl
                gc = gradient(oracle)
                gt = ge + gd + gk
                # Same selected entropy objective as the failed first round.
                with torch.no_grad():
                    mask = old.uncertainty(logits.float().softmax(1)) < .5
                if mask.any():
                    with torch.amp.autocast("cuda"):
                        filtered_loss = model.softmax_entropy(logits)[mask].mean()
                    gf = gradient(filtered_loss) * model.lambda_ent
                else:
                    gf = torch.zeros_like(ge)
                with torch.no_grad(), torch.amp.autocast("cuda"):
                    before = residuals(model, cache["tokens"], gate)
                batch.update({"gate": gate, "entropy": float(entropy.detach()),
                    "diversity": float(diversity.detach()), "kl": float(kl.detach()),
                    "entropy_gradient_norm": float(ge.norm()), "diversity_gradient_norm": float(gd.norm()),
                    "kl_gradient_norm": float(gk.norm()),
                    "filtered_entropy_gradient_norm": float(gf.norm()),
                    "entropy_vs_diversity_cosine": cosine(ge, gd),
                    "entropy_vs_ce_cosine": cosine(ge, gc), "diversity_vs_ce_cosine": cosine(gd, gc),
                    "total_vs_ce_cosine": cosine(gt, gc),
                    "filtered_total_vs_ce_cosine": cosine(gf + gd + gk, gc),
                    "entropy_selected": int(mask.sum())})
                assert all(p.grad is None for p in parameters)
                model.scaler.scale(total).backward()
                model.scaler.step(model.optimizer)
                model.scaler.update()
                model.optimizer.zero_grad()
                with torch.no_grad(), torch.amp.autocast("cuda"):
                    after = residuals(model, cache["tokens"], gate)
                for side, z in zip(("a", "v"), cache["tokens"]):
                    denom = z.float().norm().clamp_min(1e-12)
                    batch[side + "_feature_step"] = float((after[side]-before[side]).norm()/denom)
                    batch[side + "_residual_ratio"] = float(after[side].norm()/denom)
            batches.append(batch)
            if args.variant != "baseline":
                break
        expected = previous["rows"][key]
        order = order[:len(predictions)]
        assert order == expected["ids"][:len(order)] and labels_all == expected["labels"][:len(order)]
        mismatches = sum(a != b for a, b in zip(predictions, expected["predictions"][:len(order)]))
        output["rows"][key] = {"n": len(order), "correct": sum(a == b for a,b in zip(predictions,labels_all)),
                               "prediction_mismatches": mismatches, "batches": batches}
        old.write_json(args.run_dir / f"probe-{args.variant}.json", output)
        print(json.dumps({"variant": args.variant, "condition": key, "mismatches": mismatches,
                          "correct": output["rows"][key]["correct"]}), flush=True)
        assert mismatches == 0, "Probe changed actual predictions; do not interpret as faithful dynamics"
    output["complete"] = True
    old.write_json(args.run_dir / f"probe-{args.variant}.json", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("baseline", "plastic_linear384", "plastic_relu384"), required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    args = p.parse_args()
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.previous = args.previous.resolve()
    main(args)
