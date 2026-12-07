"""Development labels enter offline statistics/CE probes only, never adaptation."""
import gc
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

import ks50_roadmap as trial
from methods.dasp import calculate_redundancy_with_filter


def flat_grad(loss, params):
    # A small fixed diagnostic scale prevents FP16 underflow; no .grad writes.
    gradients = torch.autograd.grad(loss * 32, params, retain_graph=True, allow_unused=True)
    result = torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().flatten() / 32
                        for p, g in zip(params, gradients)])
    assert torch.isfinite(result).all()
    assert all(p.grad is None for p in params)
    return result


def run(directory):
    trial.setup()
    directory = Path(directory)
    cfg, model = trial.make_model(1, "control")
    coverage, first_inputs = {}, {}
    for key in trial.CONDITIONS:
        if key == "clean":
            continue
        model.reset()
        loader, _ = trial.make_loader(cfg, key)
        counts = {str(k): {"covered": 0, "rescue": 0, "exclude_correct": 0} for k in (3, 5)}
        n, joint_errors, routed = 0, 0, 0
        for audio, video, labels in loader:
            if key not in first_inputs:
                first_inputs[key] = (audio, video, labels)
            x = (audio.cuda(), video.cuda())
            target = labels.cuda()
            with torch.no_grad(), torch.amp.autocast("cuda"):
                _, za, zv, ha, hv = model.source_forward(x)
                ra, rv = calculate_redundancy_with_filter(ha, hv)
                gate = "a" if ra > rv else "v"
                teacher = model.model.module.forward_decoder(zv if gate == "a" else za)
            output = model(x)
            wrong = output.argmax(1) != target
            n += len(labels)
            joint_errors += int(wrong.sum())
            routed += int(abs(ra-rv) > model.delta) * len(labels)
            for k in (3, 5):
                covered = teacher.topk(k, 1).indices.eq(target[:, None]).any(1)
                row = counts[str(k)]
                row["covered"] += int(covered.sum())
                row["rescue"] += int((covered & wrong).sum())
                row["exclude_correct"] += int((~covered & ~wrong).sum())
        for row in counts.values():
            row.update(coverage=row["covered"]/n, rescue_fraction=row["rescue"]/n,
                       exclusion_fraction=row["exclude_correct"]/n,
                       net_fraction=(row["rescue"]-row["exclude_correct"])/n)
        coverage[key] = {"n": n, "joint_errors": joint_errors, "routed_samples": routed, "topk": counts}
        print("COVERAGE " + json.dumps({"condition": key, **coverage[key]}), flush=True)
    del model, output, teacher, za, zv, ha, hv, x
    gc.collect()
    torch.cuda.empty_cache()
    probes = {}
    for variant in ("plastic_lr4", "bias_lr4", "ln4_lr4", "ln4_bias_lr4"):
        _, model = trial.make_model(1, variant)
        probes[variant] = {}
        for key, (audio, video, labels) in first_inputs.items():
            model.reset()
            with torch.enable_grad(), torch.amp.autocast("cuda"):
                output, loss, update = model.loss_calculation((audio.cuda(), video.cuda()))
                assert update
                ce = F.cross_entropy(output.float(), labels.cuda())
                side = model.last_gate
                groups = {
                    "plastic": [p for n, p in model.model.named_parameters() if n.startswith(f"external_adapter_{side}")],
                    "encoder_ln": [p for n, p in model.model.named_parameters()
                                   if n in model.ln_names and n.startswith(f"module.blocks_{side}.")],
                }
                detail = {}
                for group, params in groups.items():
                    if not params:
                        continue
                    reference = flat_grad(ce, params)
                    measures = {}
                    for term in ("entropy", "diversity", "total"):
                        gradient = flat_grad(model.diagnostic_terms[term], params)
                        denom = float(reference.norm() * gradient.norm())
                        measures[term] = {"norm": float(gradient.norm()),
                                          "ce_norm": float(reference.norm()),
                                          "cos_ce": float(torch.dot(gradient, reference))/denom if denom > 0 else None}
                    detail[group] = measures
                probes[variant][key] = {"gate": side, "groups": detail}
                assert not model.optimizer.state and all(p.grad is None for p in model.params)
            model.diagnostic_terms = {}
            model._prefixes = {}
            del output, loss, ce, reference, gradient
        print("GRADIENT_PROBE " + json.dumps({"variant": variant, "complete": True}), flush=True)
        del model, params, groups
        gc.collect()
        torch.cuda.empty_cache()
    trial.evaluation.write_json(directory / "diagnostics.json", {
        "complete": True, "label_usage": "Offline coverage and CE-gradient references only",
        "gradient_scale": 32, "coverage": coverage, "gradient_probes": probes,
        "method_sha256": trial.evaluation.digest(trial.ROOT / "experiments/dasp_roadmap.py")})


if __name__ == "__main__":
    run(sys.argv[1])
