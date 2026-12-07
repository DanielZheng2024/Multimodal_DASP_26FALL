"""Unlabeled LN/plastic feature displacement; verify official prediction parity."""
import gc
import json
from pathlib import Path
import sys
import torch
import ks50_roadmap as trial


@torch.no_grad()
def displacement(model, x):
    with torch.amp.autocast("cuda"):
        _, za, zv, _, _ = model.source_forward(x)
        side = model.last_gate
        source = za if side == "a" else zv
        adapted = model._adapted_tail(side)
        stable = getattr(model.model, "internal_adapter_" + side)(adapted)
        plastic_module = getattr(model.model, "external_adapter_" + side)
        plastic = plastic_module(adapted + stable)
        final = adapted + stable + plastic
    denominator = float(source.float().norm())
    def ratio(value):
        return float(value.float().norm()) / denominator
    values = {"ln_relative_change": ratio(adapted.float()-source.float()),
              "plastic_relative_residual": ratio(plastic),
              "stable_relative_residual": ratio(stable),
              "total_relative_change": ratio(final.float()-source.float())}
    if plastic_module.bias is not None:
        values["bias_relative_residual"] = ratio(plastic_module.bias.expand_as(source))
    model._prefixes = {}
    return values


def main(directory):
    trial.setup()
    run = Path(directory).resolve()
    output = run / "layer-displacement.json"
    assert not output.exists()
    records = {}
    for variant in ("ln4_lr4", "ln4_bias_lr4"):
        cfg, model = trial.make_model(1, variant)
        previous = json.loads((run / f"dev-1-{variant}.json").read_text())
        records[variant] = {}
        for key in trial.CONDITIONS:
            if key == "clean":
                continue
            model.reset()
            loader, order = trial.make_loader(cfg, key)
            assert order == previous["rows"][key]["ids"]
            predicted, measurements = [], []
            for index, (audio, video, _) in enumerate(loader):
                x = (audio.cuda(), video.cuda())
                logits = model(x)
                predicted.extend(logits.argmax(1).cpu().tolist())
                if index in (0, 3, 7):
                    measurements.append({"after_batch": index+1, "n": len(audio), **displacement(model, x)})
            assert predicted == previous["rows"][key]["predictions"], f"Diagnostic altered predictions: {variant}/{key}"
            records[variant][key] = measurements
        del model, logits, x
        gc.collect()
        torch.cuda.empty_cache()
        print("DISPLACEMENT " + json.dumps({"variant": variant, "predictions_match": True}), flush=True)
    trial.evaluation.write_json(output, {"complete": True, "predictions_match_official": True,
        "purpose": "Unlabeled feature displacement diagnostic only; cannot change the frozen candidate selection",
        "script_sha256": trial.evaluation.digest(__file__),
        "method_sha256": trial.evaluation.digest(trial.ROOT / "experiments/dasp_roadmap.py"), "records": records})


if __name__ == "__main__":
    main(sys.argv[1])
