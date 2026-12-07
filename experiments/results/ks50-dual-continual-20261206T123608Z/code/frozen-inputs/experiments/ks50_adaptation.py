"""Auditable single-corruption DASP experiments; upstream method stays unchanged.

Only labels in evaluate() are used for scoring. The adaptation method never sees
labels, corruption names, or the development/holdout identity of a sample.
"""

import argparse
from collections import Counter
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import ks50_single as original
from conf import cfg
from datasets.data_loading import get_test_loader
from methods.dasp import DASP, calculate_redundancy_with_filter
from models.model import get_model


VARIANTS = {
    "baseline": {"kind": "baseline"},
    "diagnostic": {"kind": "baseline", "audit": True},
    "guide_joint_025": {"kind": "guide", "target": "joint", "weight": 0.25},
    "guide_joint_1": {"kind": "guide", "target": "joint", "weight": 1.0},
    "guide_branch_025": {"kind": "guide", "target": "branch", "weight": 0.25},
    "guide_branch_1": {"kind": "guide", "target": "branch", "weight": 1.0},
    "select_entropy": {"kind": "select", "consistency": False},
    "select_consistent": {"kind": "select", "consistency": True},
    "plastic_linear384": {"kind": "plastic", "nonlinear": False},
    "plastic_relu384": {"kind": "plastic", "nonlinear": True},
}


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def uncertainty(p):
    return -(p * p.clamp_min(1e-12).log()).sum(1) / math.log(p.shape[1])


def weak_tokens(tokens):
    # Exactly the deterministic feature view used in our earlier fusion study.
    keep = torch.arange(tokens.shape[1], device=tokens.device) % 16 != 0
    return tokens[:, keep]


class FactorizedPlastic(nn.Module):
    def __init__(self, nonlinear):
        super().__init__()
        self.down = nn.Linear(768, 384, bias=False)
        self.up = nn.Linear(384, 768, bias=False)
        self.act = nn.ReLU() if nonlinear else nn.Identity()
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(3))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.act(self.down(x)))


class ExperimentalDASP(DASP):
    def __init__(self, settings, model, policy):
        self.policy = dict(policy)
        self.last = {}
        self.last_gate = None
        self.gradient_audits = []
        super().__init__(settings, model, 50)
        self.optimizer.register_step_pre_hook(self.check_gradients)

    def configure_model(self):
        super().configure_model()
        if self.policy["kind"] == "plastic":
            for side in ("a", "v"):
                setattr(self.model, "external_adapter_" + side,
                        FactorizedPlastic(self.policy["nonlinear"]).to(self.device))

    def check_gradients(self, optimizer, args, kwargs):
        # Catch accidental backbone/stable-side updates on a real adapted batch.
        gate = self.last_gate
        if gate in {row["gate"] for row in self.gradient_audits}:
            return
        allowed = {f"external_adapter_{gate}",
                   f"internal_adapter_{'v' if gate == 'a' else 'a'}"}
        observed = set()
        nonzero = set()
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                group = name.split(".")[0]
                assert group in allowed, f"Unexpected gradient: {name}"
                assert torch.isfinite(param.grad).all(), f"Nonfinite gradient: {name}"
                observed.add(group)
                if torch.count_nonzero(param.grad):
                    nonzero.add(group)
        assert nonzero, "No active adaptation gradients"
        self.gradient_audits.append({"gate": gate, "observed": sorted(observed),
                                     "nonzero": sorted(nonzero)})

    def loss_calculation(self, test_input, eps=1e-7):
        # Keep upstream forward ordering, residuals, detach, and base loss intact.
        _, z_a, z_v, h_a, h_v = self.model.module.forward(*test_input, "tta")
        r_a, r_v = calculate_redundancy_with_filter(h_a, h_v)
        routed = abs(r_a - r_v) > self.delta
        self.last = {"r_audio": r_a, "r_video": r_v, "routed": routed}
        self.last_gate = None
        if routed:
            if r_a > r_v:
                self.last_gate = "a"
                source_reliable = z_v
                z_a = z_a + self.model.internal_adapter_a(z_a)
                z_a = z_a.detach()
                z_a = z_a + self.model.external_adapter_a(z_a)
                logits_ref = self.model.module.forward_decoder(z_v)
                z_v = z_v + self.model.internal_adapter_v(z_v)
                logits_ply = self.model.module.forward_decoder(z_v)
                damaged = z_a
            else:
                self.last_gate = "v"
                source_reliable = z_a
                z_v = z_v + self.model.internal_adapter_v(z_v)
                z_v = z_v.detach()
                z_v = z_v + self.model.external_adapter_v(z_v)
                logits_ref = self.model.module.forward_decoder(z_a)
                z_a = z_a + self.model.internal_adapter_a(z_a)
                logits_ply = self.model.module.forward_decoder(z_a)
                damaged = z_v
        loss_kl = F.kl_div(F.log_softmax(logits_ply, dim=1),
                           F.softmax(logits_ref, dim=1), reduction="batchmean") if routed else 0.0
        outputs = self.model.module.forward_decoder(torch.cat((z_a, z_v), dim=1))
        entropy_values = self.softmax_entropy(outputs)
        loss_ent = entropy_values.mean()
        probs = outputs.softmax(1).clamp(eps, 1 - eps)
        p_mean = probs.mean(0)
        loss_div = (p_mean * p_mean.log()).sum()
        loss = loss_div + self.lambda_ent * loss_ent + self.lambda_kl * loss_kl
        perform_update = routed
        kind = self.policy["kind"]
        with torch.no_grad():
            joint_p = outputs.float().softmax(1)
            self.last["joint_entropy"] = uncertainty(joint_p).cpu().tolist()
        if routed and (kind == "guide" or self.policy.get("audit")):
            with torch.no_grad():
                q = logits_ref.float().softmax(1)
                q_weak = self.model.module.forward_decoder(weak_tokens(source_reliable)).float().softmax(1)
                selected = (q.max(1).values >= 0.7) & (q.argmax(1) == q_weak.argmax(1))
                self.last.update({"teacher_pred": q.argmax(1).cpu().tolist(),
                                  "teacher_confidence": q.max(1).values.cpu().tolist(),
                                  "teacher_selected": selected.cpu().tolist()})
            if kind == "guide":
                student = outputs if self.policy["target"] == "joint" else self.model.module.forward_decoder(damaged)
                if selected.any():
                    guide = F.kl_div(F.log_softmax(student[selected].float(), dim=1),
                                     q[selected], reduction="batchmean")
                    loss = loss + self.policy["weight"] * guide
                    self.last["guide_loss"] = guide.detach().item()
                else:
                    self.last["guide_loss"] = 0.0
        if routed and (kind == "select" or self.policy.get("audit")):
            with torch.no_grad():
                selected = uncertainty(joint_p) < 0.5
                self.last["entropy_selected"] = selected.cpu().tolist()
                if self.policy.get("consistency") or self.policy.get("audit"):
                    joint_weak = self.model.module.forward_decoder(torch.cat(
                        (weak_tokens(z_a.detach()), weak_tokens(z_v.detach())), dim=1)).float().softmax(1)
                    selected = selected & (joint_p.argmax(1) == joint_weak.argmax(1))
                    self.last["consistent_selected"] = selected.cpu().tolist()
            if kind == "select":
                # Only the entropy term is screened; other original terms stay unchanged.
                # Skip this batch if fewer than four confident samples are available.
                perform_update = int(selected.sum()) >= min(4, selected.numel())
                if perform_update:
                    loss = loss_div + self.lambda_ent * entropy_values[selected].mean() + self.lambda_kl * loss_kl
                self.last["update_selected"] = selected.cpu().tolist()
        self.last["updated"] = perform_update
        assert torch.isfinite(loss).item(), "Nonfinite loss"
        return outputs, loss, perform_update


class RejectMediaFallback(logging.Handler):
    def emit(self, record):
        message = record.getMessage()
        if "Error loading audio" in message or "Error loading image" in message:
            raise RuntimeError(message)


def settings_and_model(seed, variant):
    settings = cfg.clone()
    settings.merge_from_file(str(original.CONFIG))
    settings.TEST.NUM_WORKERS = 4
    settings.freeze()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = settings.CUDNN.BENCHMARK
    assert torch.cuda.is_available(), "GPU required for this experiment"
    backbone = get_model(settings, 50, "cuda")
    if variant == "baseline":
        model = DASP(settings, backbone, 50)
    else:
        model = ExperimentalDASP(settings, backbone, VARIANTS[variant])
    return settings, model.to("cuda").eval()


def summarize(rows):
    return {"corrupt_mean": float(np.mean([r["correct"] / r["n"] for k, r in rows.items() if k != "clean"])),
            "clean": rows["clean"]["correct"] / rows["clean"]["n"],
            "seconds": sum(r["seconds"] for r in rows.values()),
            "peak_MiB": max(r["peak_MiB"] for r in rows.values())}


def evaluate(phase, seed, variant, run_dir):
    settings, model = settings_and_model(seed, variant)
    splits = original.video_split()
    ids = set(splits[phase]) if phase != "full" else set(splits["dev"] + splits["holdout"])
    if phase != "dev":
        selected = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
        assert variant in selected["variants"] + ["baseline"]
        assert digest(__file__) == selected["script_sha256"]
        assert splits == selected["splits"]
    rows = {}
    out = run_dir / f"{phase}-{seed}-{variant}.json"
    assert not out.exists(), f"Refusing to overwrite {out}"
    frozen_before = {
        name: digest(ROOT / name) for name in
        ("methods/dasp.py", "models/cav_mae.py", "cfgs/ks50_c/dasp.yaml", "datasets/ks50_list/test_list.json")
    }
    initial_adapters = {k: v.detach().clone() for k, v in model.model.state_dict().items() if "adapter" in k}
    for key, condition in original.CONDITIONS.items():
        model.reset()
        for name, value in initial_adapters.items():
            assert torch.equal(model.model.state_dict()[name], value), "Reset did not restore adapter"
        loader = get_test_loader(
            setting="reset_each_shift", adaptation="dasp", dataset_name="ks50",
            data_root_dir=settings.DATA_DIR, domain_name=condition,
            domain_names_all=list(original.CONDITIONS.values()), severity=5 if condition else 0,
            num_examples=-1, rng_seed=seed, batch_size=64, workers=4)
        loader.dataset.samples = [r for r in loader.dataset.samples if r["video_id"] in ids]
        order = [r["video_id"] for r in loader.dataset.samples]
        assert len(order) == len(ids) and len(set(order)) == len(ids)
        predictions, labels_list, batch_details = [], [], []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for audio, video, labels in loader:
            outputs = model((audio.to("cuda"), video.to("cuda")))
            assert outputs.shape == (len(labels), 50) and torch.isfinite(outputs).all()
            predictions.extend(outputs.argmax(1).cpu().tolist())
            labels_list.extend(labels.tolist())
            if isinstance(model, ExperimentalDASP):
                detail = dict(model.last)
                detail["n"] = len(labels)
                batch_details.append(detail)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(predictions) == len(ids)
        if not condition:
            for name, value in initial_adapters.items():
                assert torch.equal(model.model.state_dict()[name], value), "Clean batch changed adapter"
        rows[key] = {"n": len(ids), "correct": sum(a == b for a, b in zip(predictions, labels_list)),
                     "seconds": elapsed, "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
                     "ids": order, "labels": labels_list, "predictions": predictions,
                     "batches": batch_details}
        payload = {"phase": phase, "seed": seed, "variant": variant, "policy": VARIANTS[variant],
                   "script_sha256": digest(__file__), "inputs": frozen_before,
                   "trainable_params": model.num_trainable_params,
                   "rows": rows, "gradient_audits": getattr(model, "gradient_audits", [])}
        write_json(out.with_suffix(".partial.json"), payload)
        print("RESULT " + json.dumps({"phase": phase, "seed": seed, "variant": variant,
              "condition": key, "correct": rows[key]["correct"], "n": len(ids),
              "seconds": round(elapsed, 2)}), flush=True)
    for name, sha in frozen_before.items():
        assert digest(ROOT / name) == sha, f"Changed during run: {name}"
    if isinstance(model, ExperimentalDASP):
        assert {r["gate"] for r in model.gradient_audits} == {"a", "v"}
    payload["summary"] = summarize(rows)
    payload["complete"] = True
    write_json(out, payload)
    out.with_suffix(".partial.json").unlink()
    print("COMPLETE " + json.dumps({"phase": phase, "seed": seed, "variant": variant,
                                    **payload["summary"]}), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "holdout", "full"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("datasets.AudiosetDataset").addHandler(RejectMediaFallback())
    torch.set_num_threads(4)
    evaluate(args.phase, args.seed, args.variant, args.run_dir)


if __name__ == "__main__":
    main()
