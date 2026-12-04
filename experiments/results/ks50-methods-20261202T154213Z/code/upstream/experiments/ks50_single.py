"""Paired Kinetics50 single-corruption experiments using the existing DASP evaluator components."""

import argparse
import hashlib
import json
import logging
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conf import cfg, get_num_classes
from datasets.data_loading import get_test_loader
from methods.dasp import DASP
from models.model import get_model


CONDITIONS = {
    "video_gaussian": {"video": "gaussian_noise"},
    "audio_gaussian": {"audio": "gaussian_noise"},
    "video_glass": {"video": "glass_blur"},
    "audio_traffic": {"audio": "traffic"},
    "video_fog": {"video": "fog"},
    "audio_rain": {"audio": "rain"},
    "clean": {},
}
DELTAS = (0.0, 0.025, 0.075)
FUSIONS = ("equal", "video_prior", "redundancy", "entropy", "consistency")
BLENDS = (0.10, 0.25, 0.40)
BASELINE_DELTA = 0.05
CONFIG = Path("cfgs/ks50_c/dasp.yaml")
MANIFEST = Path("datasets/ks50_list/test_list.json")


def video_split():
    by_class = defaultdict(list)
    for sample in json.loads(MANIFEST.read_text(encoding="utf-8"))["data"]:
        by_class[sample["labels"]].append(sample["video_id"])
    generator = random.Random(2026)
    development = set()
    holdout = set()
    for label in sorted(by_class):
        ids = sorted(by_class[label])
        generator.shuffle(ids)
        n_dev = round(len(ids) * 0.2)
        development.update(ids[:n_dev])
        holdout.update(ids[n_dev:])
    if development & holdout or len(development | holdout) != 2466:
        raise ValueError("Kinetics50 split must contain all 2,466 unique videos")
    return {"dev": sorted(development), "holdout": sorted(holdout)}


def entropy(probabilities):
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1)


class FusionObserver:
    def __init__(self, decode):
        self.decode = decode

    def modality(self, tokens):
        probabilities = self.decode(tokens).float().softmax(dim=1)
        # Remove every sixteenth token for one reproducible weak view.
        keep = torch.arange(tokens.shape[1], device=tokens.device) % 16 != 0
        masked = self.decode(tokens[:, keep]).float().softmax(dim=1)
        uncertainty = entropy(probabilities)
        divergence = entropy((probabilities + masked) / 2) - (uncertainty + entropy(masked)) / 2
        scores = uncertainty / math.log(probabilities.shape[1])
        disagreement = divergence.clamp_min(0) / math.log(2)
        return probabilities, scores, disagreement

    @torch.no_grad()
    def __call__(self, audio_tokens, video_tokens, redundancy, update):
        self.audio, audio_entropy, audio_js = self.modality(audio_tokens)
        self.video, video_entropy, video_js = self.modality(video_tokens)
        self.redundancy = redundancy
        self.update = update
        uncertainty = torch.stack((audio_entropy, video_entropy), dim=1)
        disagreement = torch.stack((audio_js, video_js), dim=1)
        self.audio_weights = {
            "equal": 0.5,
            "video_prior": 0.25,
            "redundancy": float(redundancy[0] < redundancy[1]) if update else 0.5,
            "entropy": (-8 * uncertainty).softmax(dim=1)[:, :1],
            "consistency": (-8 * (uncertainty + 2 * disagreement)).softmax(dim=1)[:, :1],
        }


def policy_name(policy):
    family, blend = policy
    return f"{family}@{blend:g}"


@torch.no_grad()
def evaluate_condition(model, loader, observer, policies, modality, device):
    scores = Counter({"dasp": 0, **{policy_name(policy): 0 for policy in policies}})
    diagnostics = Counter()
    n = 0
    started = perf_counter()
    for audio, video, labels in loader:
        logits = model((audio.to(device), video.to(device)))
        labels = labels.to(device)
        joint_correct = logits.argmax(dim=1).eq(labels)
        scores["dasp"] += joint_correct.sum().item()
        n += labels.numel()

        if observer is None:
            continue
        probabilities = logits.float().softmax(dim=1)
        audio_correct = observer.audio.argmax(dim=1).eq(labels)
        video_correct = observer.video.argmax(dim=1).eq(labels)
        diagnostics["batches"] += 1
        diagnostics["updates_allowed"] += int(observer.update)
        diagnostics["audio_correct_joint_wrong"] += (audio_correct & ~joint_correct).sum().item()
        diagnostics["video_correct_joint_wrong"] += (video_correct & ~joint_correct).sum().item()
        diagnostics["either_correct_joint_wrong"] += ((audio_correct | video_correct) & ~joint_correct).sum().item()
        if observer.update and modality:
            predicted = "audio" if observer.redundancy[0] > observer.redundancy[1] else "video"
            diagnostics["correctly_routed_updates"] += int(predicted == modality)
        for policy in policies:
            family, blend = policy
            audio_weight = observer.audio_weights[family]
            unimodal = audio_weight * observer.audio + (1 - audio_weight) * observer.video
            fused = (1 - blend) * probabilities + blend * unimodal
            scores[policy_name(policy)] += fused.argmax(dim=1).eq(labels).sum().item()
    return {
        "n": n,
        "correct": dict(scores),
        "seconds": round(perf_counter() - started, 2),
        "diagnostics": dict(diagnostics),
    }


def evaluate(ids, seed, delta, policies=()):
    settings = cfg.clone()
    settings.merge_from_file(str(CONFIG))
    settings.DASP.DELTA = delta
    settings.freeze()
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = settings.CUDNN.BENCHMARK
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = get_num_classes("ks50")
    backbone = get_model(settings, classes, device)
    observer = FusionObserver(backbone.module.forward_decoder) if policies else None
    model = DASP(settings, backbone, classes, observe_batch=observer).to(device).eval()

    results = {}
    for key, condition in CONDITIONS.items():
        model.reset()
        loader = get_test_loader(
            setting="reset_each_shift",
            adaptation="dasp",
            dataset_name="ks50",
            data_root_dir=settings.DATA_DIR,
            domain_name=condition,
            domain_names_all=list(CONDITIONS.values()),
            severity=5 if condition else 0,
            num_examples=-1,
            rng_seed=seed,
            batch_size=settings.TEST.BATCH_SIZE,
            workers=min(settings.TEST.NUM_WORKERS, os.cpu_count() or 1),
        )
        loader.dataset.samples = [row for row in loader.dataset.samples if row["video_id"] in ids]
        if len(loader.dataset) != len(ids):
            raise ValueError(f"{key}: missing video IDs")
        row = evaluate_condition(model, loader, observer, policies, next(iter(condition), ""), device)
        if row["n"] != len(ids):
            raise ValueError(f"{key}: evaluated {row['n']} of {len(ids)} videos")
        results[key] = row
        logging.info("delta=%.3f seed=%d condition=%s baseline=%.2f%% n=%d time=%.2fs",
                     delta, seed, key, 100 * row["correct"]["dasp"] / row["n"], row["n"], row["seconds"])
    return results


def accuracy(results, condition, name="dasp"):
    row = results[condition]
    return row["correct"][name] / row["n"]


def ranking(results, policy, clean_floor):
    clean = accuracy(results, "clean", policy)
    corrupted = mean(accuracy(results, key, policy) for key in CONDITIONS if key != "clean")
    return clean >= clean_floor, corrupted, clean


def develop(ids, seed):
    policies = [(family, blend) for family in FUSIONS for blend in BLENDS]
    with_observer = evaluate(ids, seed, BASELINE_DELTA, policies)
    plain = evaluate(ids, seed, BASELINE_DELTA)
    for key in CONDITIONS:
        if with_observer[key]["correct"]["dasp"] != plain[key]["correct"]["dasp"]:
            raise RuntimeError(f"Fusion observation changed the reference predictions on {key}")

    clean_floor = accuracy(plain, "clean") - 0.01
    selected_fusions = [
        max(((family, blend) for blend in BLENDS),
            key=lambda policy: ranking(with_observer, policy_name(policy), clean_floor))
        for family in FUSIONS
    ]
    thresholds = {str(delta): evaluate(ids, seed, delta) for delta in DELTAS}
    selected_delta = max(DELTAS, key=lambda delta: ranking(thresholds[str(delta)], "dasp", clean_floor))
    logging.info("Frozen development choices: delta=%g, fusion=%s", selected_delta, selected_fusions)
    return {
        "baseline": with_observer,
        "baseline_without_observer": plain,
        "thresholds": thresholds,
        "selected_delta": selected_delta,
        "selected_fusions": selected_fusions,
    }


def code_inputs():
    files = (CONFIG, MANIFEST, Path("methods/dasp.py"), Path("experiments/ks50_single.py"))
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "holdout"), required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    os.chdir(ROOT)
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    splits = video_split()
    inputs = code_inputs()
    ids = set(splits[args.phase])
    if args.phase == "dev":
        result = develop(ids, args.seed)
        result["splits"] = splits
        filename = "development.json"
    else:
        development = json.loads((run_dir / "development.json").read_text(encoding="utf-8"))
        if splits != development["splits"] or inputs != development["inputs"]:
            raise ValueError("Holdout must use the frozen development split and code")
        delta = development["selected_delta"]
        policies = development["selected_fusions"]
        result = {
            "baseline": evaluate(ids, args.seed, BASELINE_DELTA, policies),
            "threshold": evaluate(ids, args.seed, delta),
            "selected_delta": delta,
            "selected_fusions": policies,
        }
        filename = f"holdout-{args.seed}.json"

    result.update({
        "phase": args.phase,
        "seed": args.seed,
        "inputs": inputs,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    })
    output = run_dir / filename
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    logging.info("Saved %s", output)


if __name__ == "__main__":
    main()
