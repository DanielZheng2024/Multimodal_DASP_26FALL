"""Method-level DASP experiments: anchoring, relational transfer, and context repair."""
import argparse
import gc
import json
import logging
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import ks50_dynamics as dynamics

evaluation = dynamics.evaluation
ROOT = evaluation.ROOT
NOVEL_CONDITIONS = {"video_contrast": {"video": "contrast"}, "audio_crowd": {"audio": "crowd"}, "clean": {}}
VARIANTS = {
    "baseline": {"kind": "baseline", "family": "reference", "plastic_lr_mult": 1.0},
    "control": {"kind": "baseline", "family": "reference", "plastic_lr_mult": 1.0},
    "plastic_lr4": {"kind": "baseline", "family": "reference", "plastic_lr_mult": 4.0},
    "anchor_lr1": {"kind": "anchor", "family": "anchor", "plastic_lr_mult": 1.0, "anchor": True},
    "anchor_lr4": {"kind": "anchor", "family": "anchor", "plastic_lr_mult": 4.0, "anchor": True},
    "relation_lr1": {"kind": "relation", "family": "relation", "plastic_lr_mult": 1.0, "relation_weight": 1.0},
    "relation_lr4": {"kind": "relation", "family": "relation", "plastic_lr_mult": 4.0, "relation_weight": 1.0},
    "relation_strong_lr4": {"kind": "relation", "family": "relation", "plastic_lr_mult": 4.0, "relation_weight": 3.0},
    "anchor_relation_lr4": {"kind": "relation", "family": "relation", "plastic_lr_mult": 4.0, "relation_weight": 1.0, "anchor": True},
    "context_self_lr4": {"kind": "context", "family": "capacity_control", "plastic_lr_mult": 4.0, "context": "self"},
    "context_cross_lr4": {"kind": "context", "family": "context", "plastic_lr_mult": 4.0, "context": "cross"},
}


class ContextPlastic(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.down = nn.Linear(768, 32, bias=False)
        self.up = nn.Linear(32, 768, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(3))
        nn.init.zeros_(self.up.weight)
        self.context = None

    def forward(self, tokens):
        assert self.context is not None and len(self.context) == len(tokens)
        return self.linear(tokens) + self.up(F.relu(self.down(self.context))).unsqueeze(1)


class MechanismDASP(dynamics.DynamicsDASP):
    def configure_model(self):
        super().configure_model()
        if self.policy.get("context"):
            # Preserve the data-loader/random stream of the unmodified reference.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                for side in ("a", "v"):
                    old = getattr(self.model, "external_adapter_" + side)
                    setattr(self.model, "external_adapter_" + side, ContextPlastic(old).to(self.device))

    def __init__(self, settings, model, policy):
        super().__init__(settings, model, policy)
        self.optimizer.register_step_post_hook(self.record_step)
        if policy.get("context"):
            encode = self.model.module.forward_encoder

            def capture(audio, video):
                a, v = encode(audio, video)
                source_a, source_v = (v, a) if policy["context"] == "cross" else (a, v)
                self.model.external_adapter_a.context = F.layer_norm(source_a.detach().float().mean(1), (768,))
                self.model.external_adapter_v.context = F.layer_norm(source_v.detach().float().mean(1), (768,))
                return a, v

            self.model.module.forward_encoder = capture

    def record_step(self, optimizer, args, kwargs):
        self.last["optimizer_stepped"] = True

    def reset(self):
        super().reset()
        if self.policy.get("context"):
            self.model.external_adapter_a.context = None
            self.model.external_adapter_v.context = None

    def loss_calculation(self, test_input, eps=1e-7):
        self.decoder_records = []
        _, z_a, z_v, h_a, h_v = self.model.module.forward(*test_input, "tta")
        r_a, r_v = evaluation.calculate_redundancy_with_filter(h_a, h_v)
        routed = abs(r_a-r_v) > self.delta
        self.last = {"r_audio": r_a, "r_video": r_v, "routed": routed, "updated": routed, "optimizer_stepped": False}
        self.last_gate = None
        if routed:
            if r_a > r_v:
                self.last_gate = "a"
                reliable_h = h_v
                z_a = (z_a + self.model.internal_adapter_a(z_a)).detach()
                z_a = z_a + self.model.external_adapter_a(z_a)
                logits_ref = self.model.module.forward_decoder(z_v)
                z_v = z_v + self.model.internal_adapter_v(z_v)
                logits_stable = self.model.module.forward_decoder(z_v)
                damaged = z_a
                if self.policy.get("anchor"):
                    z_v = z_v.detach()
            else:
                self.last_gate = "v"
                reliable_h = h_a
                z_v = (z_v + self.model.internal_adapter_v(z_v)).detach()
                z_v = z_v + self.model.external_adapter_v(z_v)
                logits_ref = self.model.module.forward_decoder(z_a)
                z_a = z_a + self.model.internal_adapter_a(z_a)
                logits_stable = self.model.module.forward_decoder(z_a)
                damaged = z_v
                if self.policy.get("anchor"):
                    z_a = z_a.detach()
        kl = F.kl_div(F.log_softmax(logits_stable, dim=1), F.softmax(logits_ref, dim=1), reduction="batchmean") if routed and not self.policy.get("anchor") else 0.0
        outputs = self.model.module.forward_decoder(torch.cat((z_a,z_v), dim=1))
        ent = self.softmax_entropy(outputs).mean()
        probabilities = outputs.softmax(1).clamp(eps,1-eps)
        marginal = probabilities.mean(0)
        div = (marginal*marginal.log()).sum()
        loss = div + self.lambda_ent*ent + self.lambda_kl*kl
        self.last["joint_entropy"] = evaluation.uncertainty(outputs.detach().float().softmax(1)).cpu().tolist()
        if routed and self.policy.get("relation_weight"):
            # Match sample relationships, not teacher class predictions or coordinates.
            feature = damaged
            for block in self.model.module.blocks_u:
                feature = block(feature)
            student = self.model.module.norm(feature).float().mean(1)
            student = F.normalize(student-student.mean(0,keepdim=True), dim=1, eps=1e-6)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                teacher = reliable_h.detach().float()
                teacher = F.normalize(teacher-teacher.mean(0,keepdim=True), dim=1, eps=1e-6)
                target = teacher @ teacher.T
            off_diagonal = ~torch.eye(len(student), device=student.device, dtype=torch.bool)
            # FP32 avoids collapsing small relational differences under autocast.
            with torch.amp.autocast("cuda", enabled=False):
                relation = F.mse_loss((student @ student.T)[off_diagonal], target.float()[off_diagonal])
            loss = loss + self.policy["relation_weight"]*relation
            self.last["relation_loss"] = float(relation.detach())
            self.last["teacher_relation_std"] = float(target[off_diagonal].std())
        assert torch.isfinite(loss)
        return outputs, loss, routed


def settings_and_model(seed, variant):
    settings = evaluation.cfg.clone()
    settings.merge_from_file(str(evaluation.original.CONFIG))
    settings.TEST.NUM_WORKERS = 4
    settings.freeze()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = settings.CUDNN.BENCHMARK
    assert torch.cuda.is_available()
    backbone = dynamics.get_model(settings, 50, "cuda")
    model = dynamics.DASP(settings, backbone, 50) if variant == "baseline" else MechanismDASP(settings, backbone, VARIANTS[variant])
    return settings, model.cuda().eval()


def evaluate(phase, seed, variant, directory, suite="original"):
    run = Path(directory).resolve()
    assert suite == "original" or phase == "holdout"
    if phase != "dev":
        selection = json.loads((run/"selection.json").read_text())
        assert variant in selection["variants"] + selection["controls"]
        assert selection["method_sha256"] == evaluation.digest(__file__)
    settings, model = settings_and_model(seed, variant)
    splits = evaluation.original.video_split()
    ids = set(splits[phase]) if phase != "full" else set(splits["dev"]+splits["holdout"])
    if phase != "dev":
        assert splits == selection["splits"]
    conditions = evaluation.original.CONDITIONS if suite == "original" else NOVEL_CONDITIONS
    out = run/f"{phase}-{seed}-{variant}.json"
    assert not out.exists()
    initial = {n:p.detach().clone() for n,p in model.model.state_dict().items() if "adapter" in n}
    rows = {}
    for key,condition in conditions.items():
        model.reset()
        assert all(torch.equal(model.model.state_dict()[n],p) for n,p in initial.items())
        loader = evaluation.get_test_loader(setting="reset_each_shift",adaptation="dasp",dataset_name="ks50",
            data_root_dir=settings.DATA_DIR,domain_name=condition,domain_names_all=list(conditions.values()),
            severity=5 if condition else 0,num_examples=-1,rng_seed=seed,batch_size=64,workers=4)
        loader.dataset.samples = [r for r in loader.dataset.samples if r["video_id"] in ids]
        order = [r["video_id"] for r in loader.dataset.samples]
        assert len(order) == len(set(order)) == len(ids)
        predictions,labels_all,batches = [],[],[]
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started = time.perf_counter()
        for audio,video,labels in loader:
            outputs = model((audio.cuda(),video.cuda()))
            assert outputs.shape == (len(labels),50) and torch.isfinite(outputs).all()
            predictions.extend(outputs.argmax(1).cpu().tolist());labels_all.extend(labels.tolist())
            if isinstance(model,MechanismDASP):
                batches.append({**model.last,"n":len(labels),"gate":model.last_gate})
        torch.cuda.synchronize()
        assert len(predictions)==len(ids)
        if not condition or VARIANTS[variant].get("anchor"):
            for name,value in initial.items():
                if not condition or name.startswith("internal_adapter_"):
                    assert torch.equal(model.model.state_dict()[name],value),f"Protected parameter changed: {name}"
        rows[key] = {"n":len(ids),"correct":sum(p==y for p,y in zip(predictions,labels_all)),"seconds":time.perf_counter()-started,
            "peak_MiB":torch.cuda.max_memory_allocated()/2**20,"ids":order,"labels":labels_all,"predictions":predictions,"batches":batches}
        result = {"phase":phase,"suite":suite,"seed":seed,"variant":variant,"policy":VARIANTS[variant],
            "method_sha256":evaluation.digest(__file__),"trainable_params":model.num_trainable_params,
            "rows":rows,"gradient_audits":getattr(model,"gradient_audits",[])}
        evaluation.write_json(out.with_suffix(".partial.json"),result)
        print("RESULT "+json.dumps({"suite":suite,"phase":phase,"seed":seed,"variant":variant,"condition":key,
            "correct":rows[key]["correct"],"n":len(ids),"seconds":rows[key]["seconds"]}),flush=True)
    if isinstance(model,MechanismDASP):
        used = {b["gate"] for row in rows.values() for b in row["batches"] if b["updated"]}
        assert {a["gate"] for a in model.gradient_audits} == used
    result.update(complete=True,summary=evaluation.summarize(rows))
    evaluation.write_json(out,result);out.with_suffix(".partial.json").unlink()
    print("COMPLETE "+json.dumps(result["summary"]),flush=True)
    del model
    gc.collect();torch.cuda.empty_cache()
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['dev','holdout','full'],required=True)
    p.add_argument('--suite',choices=['original','novel'],default='original')
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    args=p.parse_args()
    os.chdir(ROOT);torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    logging.getLogger('datasets.AudiosetDataset').addHandler(evaluation.RejectMediaFallback())
    evaluate(args.phase,args.seed,args.variant,args.run_dir,args.suite)
