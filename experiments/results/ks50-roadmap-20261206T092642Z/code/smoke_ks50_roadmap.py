"""Mathematical queue checks and actual batch invariants before pilot scoring."""
import gc
import json
from pathlib import Path
import sys
import torch

import ks50_roadmap as trial
from dasp_roadmap import MarginalQueue, VARIANTS


def queue_checks():
    torch.manual_seed(3)
    logits = torch.randn(3, 5, requires_grad=True)
    probabilities = logits.softmax(1)
    queue = MarginalQueue(8, 5, "cpu")
    queue.append(torch.randn(2, 5).softmax(1))
    raw = queue.marginal(probabilities)
    expected = torch.cat((queue.values[3:], probabilities)).mean(0)
    assert torch.allclose(raw, expected)
    loss = lambda p: (p * p.log()).sum()
    raw_gradient = torch.autograd.grad(loss(raw), logits, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(loss(expected), logits, retain_graph=True)[0]
    normalized = queue.marginal(probabilities, True)
    normalized_gradient = torch.autograd.grad(loss(normalized), logits)[0]
    assert torch.allclose(raw_gradient, expected_gradient, atol=1e-7)
    assert torch.allclose(normalized_gradient, raw_gradient * (8/3), atol=1e-7)
    assert float(raw_gradient.norm()) > 0
    previous = queue.values.clone()
    queue.append(probabilities)
    assert queue.real_count == 5 and not queue.values.requires_grad
    assert torch.equal(queue.values[:5], previous[3:])
    assert torch.equal(queue.values[-3:], probabilities.detach())
    return {"fifo": True, "detached_history": True, "current_gradient": True,
            "raw_gradient_matches_explicit_queue": True, "normalized_gradient_ratio": 8/3}


def run(directory):
    trial.setup()
    directory = Path(directory)
    math_checks = queue_checks()
    inputs = {}
    cfg = trial.evaluation.cfg.clone()
    cfg.merge_from_file(str(trial.evaluation.original.CONFIG))
    for key in ("video_gaussian", "audio_gaussian", "clean"):
        loader, _ = trial.make_loader(cfg, key)
        audio, video, _ = next(iter(loader))
        inputs[key] = (audio, video)
    records, reference = {}, {}
    for variant in VARIANTS:
        _, model = trial.make_model(1, variant)
        initial = {n: p.detach().clone() for n, p in model.model.named_parameters() if p.requires_grad}
        records[variant] = {}
        for key, values in inputs.items():
            model.reset()
            x = tuple(t.cuda() for t in values)
            with torch.enable_grad(), torch.amp.autocast("cuda"):
                pre, _, _ = model.loss_calculation(x)
                pre = pre.detach().clone()
            model.reset()
            torch.cuda.reset_peak_memory_stats()
            result = model(x)
            assert torch.equal(pre, result), f"Prediction timing mismatch: {variant}/{key}"
            predicted = result.argmax(1)
            if variant == "baseline":
                reference[key] = predicted.detach().clone()
            assert torch.equal(predicted, reference[key]), f"Nonidentity: {variant}/{key}"
            detail = dict(getattr(model, "last", {}))
            expected_side = "v" if key.startswith("video") else "a"
            if key == "clean":
                for name, p in model.model.named_parameters():
                    if name in initial:
                        assert torch.equal(p, initial[name]), f"Clean changed {name}"
                assert getattr(model, "queue", None) is None
            else:
                for name, p in model.model.named_parameters():
                    if name in getattr(model, "ln_names", set()):
                        if name.startswith(f"module.blocks_{expected_side}."):
                            assert not torch.equal(p, initial[name]), f"Inactive damaged LN: {name}"
                        else:
                            assert torch.equal(p, initial[name]), f"Reliable LN changed: {name}"
                if variant != "baseline":
                    assert detail["gate"] == expected_side and detail["optimizer_steps"] == 1
                    model(x)
                    assert model.last["r_audio"] == detail["r_audio"]
                    assert model.last["r_video"] == detail["r_video"]
                    count = model.actual_steps
                    clean = model(tuple(t.cuda() for t in inputs["clean"]))
                    assert torch.equal(clean.argmax(1), reference["clean"])
                    assert model.actual_steps == count
            peak = torch.cuda.max_memory_allocated() / 2**20
            model.reset()
            assert not model.optimizer.state
            for name, p in model.model.named_parameters():
                if name in initial:
                    assert torch.equal(p, initial[name]), name
            assert getattr(model, "queue", None) is None
            records[variant][key] = {"initial_predictions_match": True,
                                      "prediction_before_update": True,
                                      "reset_verified": True, "peak_MiB": peak,
                                      "first_step": detail}
        print("SMOKE " + json.dumps({"variant": variant, "passed": True}), flush=True)
        del model, initial, pre, result, x
        gc.collect()
        torch.cuda.empty_cache()
    trial.evaluation.write_json(directory / "smoke.json", {
        "complete": True, "math": math_checks, "records": records,
        "method_sha256": trial.evaluation.digest(trial.ROOT / "experiments/dasp_roadmap.py")})


if __name__ == "__main__":
    run(sys.argv[1])
