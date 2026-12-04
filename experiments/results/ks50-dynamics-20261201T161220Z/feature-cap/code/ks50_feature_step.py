"""Clip plastic-adapter updates in token-feature space, using no labels."""
import argparse
import json
import logging
import os
from pathlib import Path

import torch

import ks50_dynamics as dynamics

VARIANTS = {
    "cap_off": {"kind": "lr", "role": "reference", "plastic_lr_mult": 4.0, "cap": None},
    "cap_006": {"kind": "lr", "role": "mechanism", "plastic_lr_mult": 4.0, "cap": 0.06},
    "cap_010": {"kind": "lr", "role": "mechanism", "plastic_lr_mult": 4.0, "cap": 0.10},
    "cap_014": {"kind": "lr", "role": "mechanism", "plastic_lr_mult": 4.0, "cap": 0.14},
}


class FeatureStepDASP(dynamics.DynamicsDASP):
    def __init__(self, settings, model, policy):
        super().__init__(settings, model, policy)
        if policy["cap"] is not None:
            self.optimizer.register_step_pre_hook(self.before_proposal)
            self.optimizer.register_step_post_hook(self.after_proposal)

    @torch.no_grad()
    def before_proposal(self, optimizer, args, kwargs):
        raw = self.decoder_records[0][0]
        side = self.last_gate
        tokens = raw[:, :512] if side == "a" else raw[:, 512:]
        self._cap_module = getattr(self.model, "external_adapter_" + side)
        self._cap_parameters = list(self._cap_module.parameters())
        assert len(self._cap_parameters) == 1, "Linear plastic adapter required for exact step scaling"
        self._cap_old_parameters = [p.detach().clone() for p in self._cap_parameters]
        self._cap_denominator = tokens.float().norm().clamp_min(1e-12)
        with torch.amp.autocast("cuda"):
            self._cap_input = tokens + getattr(self.model, "internal_adapter_" + side)(tokens)
            self._cap_before = self._cap_module(self._cap_input).float()

    @torch.no_grad()
    def after_proposal(self, optimizer, args, kwargs):
        with torch.amp.autocast("cuda"):
            after = self._cap_module(self._cap_input).float()
        proposed = float((after-self._cap_before).norm()/self._cap_denominator)
        scale = min(1.0, self.policy["cap"]/max(proposed,1e-12))
        if scale < 1:
            for p, old in zip(self._cap_parameters,self._cap_old_parameters):
                p.copy_(old + scale*(p-old))
            with torch.amp.autocast("cuda"):
                after = self._cap_module(self._cap_input).float()
        actual = float((after-self._cap_before).norm()/self._cap_denominator)
        assert actual <= self.policy["cap"]*1.005 + 1e-5, "Feature step exceeded its cap"
        self.last.update(proposed_feature_step=proposed, actual_feature_step=actual,
                         step_scale=scale, clipped=scale < 1)
        if "first_step_ratio" in self.last:
            self.last["first_step_ratio"] = float(after.norm()/self._cap_denominator)
        self._cap_old_parameters = None
        self._cap_input = self._cap_before = self._cap_denominator = None


def main(args):
    evaluation = dynamics.evaluation
    os.chdir(evaluation.ROOT)
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("datasets.AudiosetDataset").addHandler(evaluation.RejectMediaFallback())
    run = args.run_dir.resolve()
    if args.phase != "dev":
        selection = json.loads((run/"selection.json").read_text())
        assert selection["intervention_sha256"] == evaluation.digest(__file__)
        assert selection["parent_intervention_sha256"] == evaluation.digest(dynamics.__file__)
    dynamics.VARIANTS = VARIANTS
    dynamics.DynamicsDASP = FeatureStepDASP
    evaluation.VARIANTS = VARIANTS
    evaluation.settings_and_model = dynamics.settings_and_model
    result = evaluation.evaluate(args.phase,args.seed,args.variant,run)
    result["intervention_sha256"] = evaluation.digest(__file__)
    result["parent_intervention_sha256"] = evaluation.digest(dynamics.__file__)
    evaluation.write_json(run/f"{args.phase}-{args.seed}-{args.variant}.json",result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('dev','holdout','full'),required=True)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--variant',choices=VARIANTS,required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    main(parser.parse_args())
