"""Audit completed results and summarize all pilot variants, including failures."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def bootstrap(run, variant, reference):
    matrix = []
    ids = None
    for seed in (1, 2, 3):
        candidate = read(run / f"holdout-{seed}-{variant}.json")
        control = read(run / f"holdout-{seed}-{reference}.json")
        for key, row in candidate["rows"].items():
            if key == "clean":
                continue
            other = control["rows"][key]
            assert row["ids"] == other["ids"] and row["labels"] == other["labels"]
            mapping = {video: int(p == y) - int(q == y)
                       for video, p, q, y in zip(row["ids"], row["predictions"], other["predictions"], row["labels"])}
            if ids is None:
                ids = sorted(mapping)
            assert ids == sorted(mapping)
            matrix.append([mapping[video] for video in ids])
    per_video = np.mean(matrix, axis=0)
    generator = np.random.default_rng(20261206)
    draws = np.concatenate([per_video[generator.integers(0, len(ids), (250, len(ids)))].mean(1)
                            for _ in range(20)])
    return {"gain_pp": float(per_video.mean()*100),
            "ci95_pp": (np.quantile(draws, [.025, .975])*100).tolist(),
            "cluster": "video_id across all seeds and conditions", "draws": 5000}


def main(directory):
    run = Path(directory).resolve()
    protocol = read(run / "protocol.json")
    selection = read(run / "selection.json")
    results = {}
    for phase in ("dev", "stress_forward", "stress_reverse", "holdout"):
        for path in sorted(run.glob(phase + "-*.json")):
            if path.name.endswith(".partial.json"):
                continue
            value = read(path)
            assert value["complete"]
            assert value["method_sha256"] == protocol["hashes"]["experiments/dasp_roadmap.py"]
            split = "holdout" if phase == "holdout" else "dev"
            for key, row in value["rows"].items():
                assert len(set(row["ids"])) == row["n"] == len(protocol["splits"][split])
                assert set(row["ids"]) == set(protocol["splits"][split])
                assert len(row["predictions"]) == len(row["labels"]) == row["n"]
                assert row["correct"] == sum(a == b for a, b in zip(row["predictions"], row["labels"]))
                assert sum(b["n"] for b in row["batches"]) == row["n"]
                assert sum(b["correct"] for b in row["batches"]) == row["correct"]
                if key == "clean":
                    assert not any(b["optimizer_steps"] for b in row["batches"])
            results[path.stem] = value
    # Pair every result to the matching original baseline, including stress.
    for value in results.values():
        reference = results[f'{value["phase"]}-{value["seed"]}-baseline']
        for key, row in value["rows"].items():
            other = reference["rows"][key]
            assert row["ids"] == other["ids"] and row["labels"] == other["labels"]
            if key == "clean":
                assert row["predictions"] == other["predictions"]
    assert not any(read(run / "control-parity.json").values())
    summary = {"complete": True, "audited_jobs": len(results), "selection": selection,
               "results": {name: value["summary"] for name, value in results.items()},
               "confirmation": {name: {ref: bootstrap(run, name, ref) for ref in ("baseline", "plastic_lr4")}
                                for name in selection["variants"]}}
    write(run / "summary.json", summary)
    with (run / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["phase", "seed", "variant", "condition", "n", "correct", "accuracy", "seconds", "peak_MiB"])
        for value in results.values():
            for key, row in value["rows"].items():
                writer.writerow([value["phase"], value["seed"], value["variant"], key, row["n"], row["correct"],
                                 row["correct"]/row["n"], row["seconds"], row["peak_MiB"]])
    lines = ["# DASP roadmap 首轮结果", "", "运行目录：`" + run.name + "`。开发集每条件498视频，batch64、seed1；当前batch先预测后更新。", "",
             "## 开发集", "", "| 变体 | 六项均值 % | 相对×4 pp | 视觉 % | 音频 % | 秒 | 峰值 MiB |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    strong = results["dev-1-plastic_lr4"]["summary"]["corrupt_mean"]
    for name in protocol["variants"]:
        row = results["dev-1-" + name]["summary"]
        lines.append(f'| {name} | {100*row["corrupt_mean"]:.3f} | {100*(row["corrupt_mean"]-strong):+.3f} | {100*row["video_mean"]:.3f} | {100*row["audio_mean"]:.3f} | {row["seconds"]:.1f} | {row["peak_MiB"]:.0f} |')
    lines.extend(["", "## 长流诊断", "", "每个模态依次经过三种开发损坏，每条件8批；域间不重置。同一视频在不同损坏下重复出现。本表均相对同顺序的×4对照。", "",
                  "| 顺序 | 变体 | 全程 pp | 前8批 pp | 后16批 pp | 视觉后段 pp | 音频后段 pp |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for phase in ("stress_forward", "stress_reverse"):
        reference = results[phase + "-1-plastic_lr4"]["summary"]
        for name, value in results.items():
            if value["phase"] != phase:
                continue
            row = value["summary"]
            columns = [100*(row[key]-reference[key]) for key in ("corrupt_mean", "corrupt_early", "corrupt_late", "video_late", "audio_late")]
            lines.append("| " + " | ".join([phase, value["variant"], *[f"{x:+.3f}" for x in columns]]) + " |")
    lines.extend(["", "## 选择与核验", "", "晋级候选：" + (", ".join(selection["variants"]) or "无，固定候选未同时通过开发与长流门槛。"), "",
                  f"已审计 {len(results)} 项评测的划分、样本顺序、标签、预测计数和干净不更新；关闭机制的control与原版逐条一致。", "",
                  "现有留出视频已用于历史实验；若有三种子确认，按视频ID聚类配对bootstrap，单独记录于summary.json。新的类型/强度尚未在本轮评估。"])
    (run / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"audited_jobs": len(results), "selected": selection["variants"]}))


if __name__ == "__main__":
    main(sys.argv[1])
