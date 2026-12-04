"""Second-round interventions motivated by the development dynamics probe.

No labels, corruption identifiers, or supervised diagnostic gradients enter
these methods. The first-round evaluator is reused without changing its file.
"""
import argparse
import json
import logging
import os
from pathlib import Path
import random

import numpy as np
import torch

import ks50_adaptation as evaluation
from methods.dasp import DASP
from models.model import get_model

VARIANTS = {
    "baseline": {"kind": "baseline", "role": "reference"},
    "control": {"kind": "baseline", "role": "reference"},
    "audio_div_0": {"kind": "conditional_div", "factor": 0.0, "role": "mechanism"},
    "audio_div_05": {"kind": "conditional_div", "factor": 0.5, "role": "mechanism"},
    "global_div_05": {"kind": "div_scale", "factor": 0.5, "role": "simple"},
    "ema_div_05": {"kind": "ema_div", "beta": 0.5, "role": "mechanism"},
    "ema_div_09": {"kind": "ema_div", "beta": 0.9, "role": "mechanism"},
    "plastic_lr2": {"kind": "lr", "plastic_lr_mult": 2.0, "role": "simple"},
    "plastic_lr4": {"kind": "lr", "plastic_lr_mult": 4.0, "role": "simple"},
    "global_lr2": {"kind": "lr", "global_lr_mult": 2.0, "role": "simple"},
    # Geometric means of six unlabeled first-update magnitude ratios. These
    # multipliers were fixed before evaluating any second-round candidate.
    "linear_calibrated": {"kind": "plastic", "nonlinear": False,
                          "plastic_lr_mult": 2.411656440253262, "role": "mechanism"},
    "relu_calibrated": {"kind": "plastic", "nonlinear": True,
                        "plastic_lr_mult": 3.254421080850099, "role": "mechanism"},
}


class DynamicsDASP(evaluation.ExperimentalDASP):
    def __init__(self, settings, model, policy):
        super().__init__(settings, model, policy)
        self.marginal = None
        self.recorded_step = False
        self.decoder_records = []
        decode = self.model.module.forward_decoder

        def capture(x):
            y = decode(x)
            self.decoder_records.append((x, y))
            return y

        self.model.module.forward_decoder = capture
        self.optimizer.register_step_post_hook(self.record_first_step)

    def setup_optimizer(self):
        multiplier = self.policy.get("plastic_lr_mult", 1.0)
        if multiplier == 1:
            return super().setup_optimizer()
        plastic, stable = [], []
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                (plastic if name.startswith("external_adapter_") else stable).append(parameter)
        assert len(plastic) + len(stable) == len(self.params)
        return torch.optim.Adam([
            {"params": plastic, "lr": self.cfg.OPTIM.LR * multiplier},
            {"params": stable, "lr": self.cfg.OPTIM.LR}],
            betas=(self.cfg.OPTIM.BETA, 0.999), weight_decay=self.cfg.OPTIM.WD)

    def reset(self):
        super().reset()
        self.marginal = None
        self.recorded_step = False
        self.decoder_records = []

    @torch.no_grad()
    def record_first_step(self, optimizer, args, kwargs):
        if self.recorded_step:
            return
        self.recorded_step = True
        raw = self.decoder_records[0][0]
        side = self.last_gate
        tokens = raw[:, :512] if side == "a" else raw[:, 512:]
        with torch.amp.autocast("cuda"):
            stable = getattr(self.model, "internal_adapter_" + side)(tokens)
            correction = getattr(self.model, "external_adapter_" + side)(tokens + stable)
        self.last["first_step_ratio"] = float(correction.float().norm()/tokens.float().norm())

    def loss_calculation(self, test_input, eps=1e-7):
        self.decoder_records = []
        outputs, loss, update = super().loss_calculation(test_input, eps)
        if not update:
            return outputs, loss, update
        kind = self.policy["kind"]
        if kind in {"conditional_div", "div_scale", "ema_div"}:
            probabilities = outputs.softmax(1).clamp(eps, 1-eps)
            marginal = probabilities.mean(0)
            original_diversity = (marginal * marginal.log()).sum()
            if kind == "ema_div":
                current = marginal.float()
                beta = self.policy["beta"]
                self.marginal = current.detach() if self.marginal is None else (
                    beta*self.marginal + (1-beta)*current.detach())
                # Smooth the value while preserving the derivative of this
                # batch's marginal; EMA must not silently scale its gradient.
                smoothed = current + (self.marginal-current).detach()
                new_diversity = (smoothed * smoothed.clamp_min(eps).log()).sum()
                loss = loss - original_diversity + new_diversity
                self.last["ema_beta"] = beta
            else:
                factor = self.policy["factor"] if kind == "div_scale" or self.last_gate == "a" else 1.0
                loss = loss + (factor-1.0)*original_diversity
                self.last["diversity_factor"] = factor
        assert torch.isfinite(loss)
        return outputs, loss, update


def settings_and_model(seed, variant):
    settings = evaluation.cfg.clone()
    settings.merge_from_file(str(evaluation.original.CONFIG))
    settings.TEST.NUM_WORKERS = 4
    settings.OPTIM.LR *= VARIANTS[variant].get("global_lr_mult", 1.0)
    settings.freeze()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = settings.CUDNN.BENCHMARK
    assert torch.cuda.is_available()
    backbone = get_model(settings, 50, "cuda")
    model = DASP(settings, backbone, 50) if variant == "baseline" else DynamicsDASP(settings, backbone, VARIANTS[variant])
    return settings, model.cuda().eval()


def main(args):
    os.chdir(evaluation.ROOT)
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("datasets.AudiosetDataset").addHandler(evaluation.RejectMediaFallback())
    run = args.run_dir.resolve()
    if args.phase != "dev":
        selection = json.loads((run / "selection.json").read_text())
        assert selection["intervention_sha256"] == evaluation.digest(__file__)
    evaluation.VARIANTS = VARIANTS
    evaluation.settings_and_model = settings_and_model
    result = evaluation.evaluate(args.phase, args.seed, args.variant, run)
    result["intervention_sha256"] = evaluation.digest(__file__)
    evaluation.write_json(run / f"{args.phase}-{args.seed}-{args.variant}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "holdout", "full"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    main(parser.parse_args())
