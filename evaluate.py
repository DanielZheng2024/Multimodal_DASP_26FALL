"""Evaluate one online adaptation method or reproduce a comparison table."""

import argparse
import csv
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import yaml
from torch.utils.data import default_collate

from datasets.loader import Clip, Media, conditions, ordered_clips
from datasets.mixed_stream import streams
from methods.dasp import DASP
from methods.ours.dual import Dual
from methods.ours.routing import Reference
from models.cav_mae import CAVMAE

ROOT = Path(__file__).resolve().parent
FIELDS = ["dataset", "method", "seed", "condition", "group", "samples", "correct", "top1"]


def load_config(dataset):
    config = {}
    for name in ("dasp", dataset, "mixed"):
        with (ROOT / "configs" / f"{name}.yaml").open(encoding="utf8") as file:
            config.update(yaml.safe_load(file))
    config["lambda_ent"] = config["lambda_ent"][dataset]
    return config


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["ks50", "vggsound"])
    parser.add_argument("--protocol", choices=["baseline", "main", "mixed"], default="main")
    jobs = parser.add_mutually_exclusive_group(required=True)
    jobs.add_argument("--method", help="One method from the selected protocol")
    jobs.add_argument("--table", action="store_true", help="Run all methods and seeds")
    parser.add_argument("--seed", type=int, help="Model seed (also sets order outside mixed)")
    parser.add_argument(
        "--condition", help="One condition, e.g. dual_gaussian_noise_fog or sparse_GF"
    )
    parser.add_argument(
        "--data", type=Path, help="Folder containing the audio and frame directories"
    )
    parser.add_argument("--ckpt", type=Path, default=ROOT / "ckpt", help="Checkpoint directory")
    parser.add_argument("--prepared", action="store_true", help="Read pre-generated -C media")
    parser.add_argument("--output", type=Path, help="Output CSV path")
    args = parser.parse_args()
    cfg = load_config(args.dataset)
    if args.protocol == "mixed":
        if args.dataset != "vggsound" or args.prepared:
            parser.error("Mixed streams use clean VGGSound files with online corruption.")
        methods = {name: [1] for name in ("batch", "whole", "clip", "sample")}
        names = [f"{stream}_{pair}" for stream, pairs in cfg["streams"].items() for pair in pairs]
    else:
        baseline = args.protocol == "baseline"
        methods = {"source": [1], "dasp": [1]} if baseline else cfg["main_seeds"]
        names = [name for name, _, _ in conditions(baseline)]
    if args.method and args.method not in methods:
        parser.error("Available methods: " + ", ".join(methods))
    if args.condition and args.condition not in names:
        parser.error("Available conditions: " + ", ".join(names))
    if args.table and args.seed is not None:
        parser.error("--table uses the seeds defined by the protocol.")
    if args.method:
        args.seed = 1 if args.seed is None else args.seed
        methods = {args.method: [args.seed]}
    args.data = args.data or ROOT / "data" / cfg["directory"]
    stem = f"{args.dataset}_{args.protocol}_{args.method or 'table'}"
    if args.method:
        stem += f"_{args.seed}"
    if args.condition:
        stem += "_" + args.condition
    args.output = args.output or ROOT / "outputs" / f"{stem}.csv"
    return args, cfg, methods


def batches(dataset, batch_size, pool):
    for start in range(0, len(dataset), batch_size):
        indices = range(start, min(start + batch_size, len(dataset)))
        audio, video, labels = default_collate(list(pool.map(dataset.__getitem__, indices)))
        yield audio.cuda(), video.cuda(), labels


@torch.no_grad()
def fit_reference(model, loader):
    embeddings = {"a": [], "v": []}
    with torch.autocast("cuda"):
        for audio, video, _ in loader:
            frozen = model.encode(audio, video)
            for side in "av":
                embeddings[side].append(frozen[side].embedding.float())
    return {side: Reference(torch.cat(values)) for side, values in embeddings.items()}


def scenarios(args, cfg, seed):
    if args.protocol == "mixed":
        yield from streams(cfg)
        return
    full = args.protocol == "baseline"
    ordered = ordered_clips(args.dataset, seed, "all" if full else "eval")
    for name, audio, video in conditions(full):
        clips = [Clip(c.name, c.label, 5 if audio else 0, 5 if video else 0) for c in ordered]
        yield name, (audio, video), clips, None


def score(predict, loader):
    hits = []
    for audio, video, labels in loader:
        logits = predict(audio, video)
        hits.extend((logits.argmax(1).cpu() == labels).tolist())
    return hits


def summarize(clips, hits, mixed):
    groups = defaultdict(list)
    for clip, hit in zip(clips, hits):
        groups[clip.group].append(hit)
    if mixed:
        groups["all"] = hits
    for group, values in groups.items():
        n, correct = len(values), sum(values)
        yield group, n, correct, round(100 * correct / n, 6)


def make_method(method, model, cfg, scaler, reference):
    if method == "source":
        return torch.autocast("cuda")(model)
    if method == "dasp":
        return DASP(model, cfg, scaler)
    return Dual(model, cfg, scaler, method, reference if method != "batch" else None)


def run(args, cfg, methods, pool):
    for seed in sorted({s for seeds in methods.values() for s in seeds}):
        torch.manual_seed(seed)
        model = CAVMAE.load(args.ckpt / cfg["checkpoint"], cfg["classes"])
        initial_rng = torch.get_rng_state()
        scale = 65536 if args.protocol == "baseline" else cfg["amp_scale"]
        scalers = {
            m: torch.amp.GradScaler("cuda", init_scale=scale)
            for m, seeds in methods.items()
            if seed in seeds
        }
        for name, pair, clips, clean in scenarios(args, cfg, seed):
            if args.condition and name != args.condition:
                continue
            media = Media(args.data, args.dataset, cfg, clips, pair, args.prepared)
            reference = None
            if clean and any(m in scalers for m in ("whole", "clip", "sample")):
                source = Media(args.data, args.dataset, cfg, clean)
                reference = fit_reference(model, batches(source, cfg["batch_size"], pool))

            for method, scaler in scalers.items():
                # Reset adapters and Adam at every shift. Keep their state within the stream.
                torch.set_rng_state(initial_rng)
                predict = make_method(method, model, cfg, scaler, reference)
                print(f"{args.dataset}  {method}  seed {seed}  {name}", flush=True)
                hits = score(predict, batches(media, cfg["batch_size"], pool))
                for stats in summarize(clips, hits, clean is not None):
                    yield [args.dataset, method, seed, name, *stats]
                del predict
        del model


def main():
    args, cfg, methods = arguments()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        args.output.open("w", newline="", encoding="utf8") as file,
    ):
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for row in run(args, cfg, methods, pool):
            writer.writerow(row)
            file.flush()
            print(f"  {row[4]:6}  {row[6]}/{row[5]}  Top-1 {row[7]:.2f}%")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
