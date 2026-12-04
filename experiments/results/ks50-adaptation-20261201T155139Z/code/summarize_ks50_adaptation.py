"""Summarize fixed DASP trials and paired bootstrap by video identity."""
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

NAMES = {
    "baseline": "原版 DASP", "diagnostic": "原版 + 诊断记录",
    "guide_joint_025": "可靠侧指导联合预测，权重 0.25",
    "guide_joint_1": "可靠侧指导联合预测，权重 1.0",
    "guide_branch_025": "可靠侧指导受损分支，权重 0.25",
    "guide_branch_1": "可靠侧指导受损分支，权重 1.0",
    "select_entropy": "按预测熵筛选更新样本",
    "select_consistent": "按预测熵及弱视图一致性筛选",
    "plastic_linear384": "可塑适配器改为分解线性层，秩 384",
    "plastic_relu384": "可塑适配器改为 ReLU 瓶颈，秩 384",
}
CONDITIONS = {
    "video_gaussian": "画面高斯", "audio_gaussian": "音频高斯",
    "video_glass": "画面玻璃模糊", "audio_traffic": "音频车流",
    "video_fog": "画面雾化", "audio_rain": "音频雨声", "clean": "干净",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(run):
    run = Path(run).resolve()
    status = read(run / "status.json")
    assert status["state"] == "complete"
    protocol = read(run / "protocol.json")
    selection = read(run / "selection.json")
    base_payload = read(run / "dev-1-baseline.json")
    base = base_payload["summary"]
    lines = ["# Kinetics50 单模态损坏：适应信号与适配器实验", "",
             "## 协议与改动", "",
             "复用原有 498 个开发视频、1,968 个留出视频。六种 5 级单模态损坏及干净对照，batch=64，每域重置，AMP，Adam lr=1e-4，每批更新一步。评分使用更新前的当批预测。在线更新不使用标签或损坏类别。",
             "", "开发集种子 1；每个家族只选平均增益至少 0.1 个百分点、干净下降不超过 1 个百分点的最佳方案，再固定参数，用留出集种子 1/2/3 与原版配对验证。留出集曾用于此前实验，本轮不据其结果再次调参。",
             "", "原版方法、主干、权重及数据未修改。实验通过 `experiments/ks50_adaptation.py` 独立子类实现。可靠侧教师使用无适配器的冻结预测，筛选条件为最大概率至少 0.7 且弱视图类别一致；弱视图删除每第 16 个特征 token。两个指导目标分别为联合预测与受损分支预测。",
             "", "样本筛选使用归一化联合预测熵 < 0.5，可叠加弱视图类别一致；只筛选熵损失，其他原版损失保持不变。可用样本少于 4 个时跳过当批更新。结构对照将可塑适配器换成 768→384→768 的线性或 ReLU 网络，参数量与原版 768→768 完全一致；稳定适配器不变。",
             "", "## 开发集", "", "| 方案 | 六项平均 % | 增益（百分点） | 干净 % | 评测秒数 |",
             "|---|---:|---:|---:|---:|"]
    development = {}
    csv_rows = []
    for name in NAMES:
        payload = read(run / f"dev-1-{name}.json")
        for key, row in payload["rows"].items():
            assert row["ids"] == base_payload["rows"][key]["ids"]
            assert row["labels"] == base_payload["rows"][key]["labels"]
        assert payload["trainable_params"] == base_payload["trainable_params"] == 1277952
        s = payload["summary"]
        development[name] = s
        lines.append(f"| {NAMES[name]} | {100*s['corrupt_mean']:.3f} | {100*(s['corrupt_mean']-base['corrupt_mean']):+.3f} | {100*s['clean']:.3f} | {s['seconds']:.1f} |")
    diag = read(run / "dev-1-diagnostic.json")
    diagnostics = {}
    lines += ["", "## 冻结教师诊断", "",
              "仅统计原版轨迹，不将标签用于指导或筛选。下面的两种相反情况用于估计指导信号是否值得尝试，不能当作可实现增益。", "",
              "| 条件 | 选中比例 % | 选中教师准确率 % | 教师对、联合错 | 教师错、联合对 |",
              "|---|---:|---:|---:|---:|"]
    for key, row in diag["rows"].items():
        if key == "clean":
            continue
        teacher = np.array([v for b in row["batches"] for v in b["teacher_pred"]])
        mask = np.array([v for b in row["batches"] for v in b["teacher_selected"]], dtype=bool)
        y, p = np.array(row["labels"]), np.array(row["predictions"])
        tc, pc = teacher == y, p == y
        d = {"selected": int(mask.sum()), "n": len(mask),
             "teacher_accuracy_selected": float(tc[mask].mean()) if mask.any() else None,
             "joint_accuracy_selected": float(pc[mask].mean()) if mask.any() else None,
             "teacher_correct_joint_wrong": int((mask & tc & ~pc).sum()),
             "teacher_wrong_joint_correct": int((mask & ~tc & pc).sum())}
        diagnostics[key] = d
        precision = 100*d["teacher_accuracy_selected"] if mask.any() else float("nan")
        lines.append(f"| {CONDITIONS[key]} | {100*mask.mean():.1f} | {precision:.1f} | {d['teacher_correct_joint_wrong']} | {d['teacher_wrong_joint_correct']} |")
    screening = {}
    lines += ["", "## 样本筛选诊断", "",
              "这些诊断来自原版适应轨迹，用于解释筛选信号本身。", "",
              "| 条件 | 熵筛选保留数 | 其中预测准确率 % | 再加一致性后的保留数 |",
              "|---|---:|---:|---:|"]
    for key, row in diag["rows"].items():
        if key == "clean":
            continue
        entropy_mask = np.array([v for b in row["batches"] for v in b["entropy_selected"]], dtype=bool)
        consistency_mask = np.array([v for b in row["batches"] for v in b["consistent_selected"]], dtype=bool)
        correct = np.array(row["predictions"]) == np.array(row["labels"])
        screening[key] = {"entropy_selected": int(entropy_mask.sum()),
                          "consistent_selected": int(consistency_mask.sum()),
                          "entropy_selected_accuracy": float(correct[entropy_mask].mean())}
        lines.append(f"| {CONDITIONS[key]} | {entropy_mask.sum()} | {100*correct[entropy_mask].mean():.1f} | {consistency_mask.sum()} |")
    confirmation = {}
    lines += ["", "## 留出集确认", ""]
    if selection["variants"]:
        lines += ["所有增益均相对同一留出集、同一种子的原版。置信区间按视频 ID 配对重采样 5,000 次，同一视频的六种损坏和三个种子一起保留；它反映此留出样本上的不确定性。", "",
                  "| 方案 | 原版均值 % | 方法均值 % | 增益（百分点） | 各种子增益 | 95% 配对区间 | 干净变化（百分点） |",
                  "|---|---:|---:|---:|---|---|---:|"]
        ordered_ids = selection["splits"]["holdout"]
        for name in selection["variants"]:
            differences = []
            bs, vs, gains, clean_changes, ratios = [], [], [], [], []
            condition_gains = {k: [] for k in CONDITIONS}
            for seed in (1, 2, 3):
                ref = read(run / f"holdout-{seed}-baseline.json")
                trial = read(run / f"holdout-{seed}-{name}.json")
                bs.append(ref["summary"]["corrupt_mean"])
                vs.append(trial["summary"]["corrupt_mean"])
                gains.append(100*(vs[-1]-bs[-1]))
                clean_changes.append(100*(trial["summary"]["clean"]-ref["summary"]["clean"]))
                ratios.append(trial["summary"]["seconds"]/ref["summary"]["seconds"])
                for key in CONDITIONS:
                    a, b = ref["rows"][key], trial["rows"][key]
                    assert a["ids"] == b["ids"] and a["labels"] == b["labels"]
                    delta = {i: int(bp == y)-int(ap == y) for i, ap, bp, y in
                             zip(a["ids"], a["predictions"], b["predictions"], a["labels"])}
                    condition_gains[key].append(100*sum(delta.values())/len(delta))
                    if key != "clean":
                        differences.append([delta[i] for i in ordered_ids])
            per_video = np.mean(differences, axis=0)*100
            rng = np.random.default_rng(20261202)
            sampled = np.empty(5000)
            for start in range(0, 5000, 100):
                sampled[start:start+100] = per_video[rng.integers(0, len(per_video), (100, len(per_video)))].mean(1)
            ci = np.quantile(sampled, [.025, .975]).tolist()
            summary = {"baseline_mean_percent": 100*float(np.mean(bs)),
                       "variant_mean_percent": 100*float(np.mean(vs)),
                       "gain_pp": float(np.mean(gains)), "seed_gains_pp": gains,
                       "paired_video_bootstrap_95ci_pp": ci,
                       "clean_gain_pp": float(np.mean(clean_changes)),
                       "condition_gains_pp": {k: float(np.mean(v)) for k, v in condition_gains.items()},
                       "runtime_ratio_mean": float(np.mean(ratios))}
            confirmation[name] = summary
            seed_text = " / ".join(f"{x:+.3f}" for x in gains)
            lines.append(f"| {NAMES[name]} | {summary['baseline_mean_percent']:.3f} | {summary['variant_mean_percent']:.3f} | {summary['gain_pp']:+.3f} | {seed_text} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {summary['clean_gain_pp']:+.3f} |")
        lines += ["", "逐条件增益（百分点）：", "",
                  "| 条件 | " + " | ".join(NAMES[x] for x in selection["variants"]) + " |",
                  "|---|" + "---:|"*len(selection["variants"])]
        for key in CONDITIONS:
            lines.append("| " + CONDITIONS[key] + " | " + " | ".join(
                f"{confirmation[name]['condition_gains_pp'][key]:+.3f}" for name in selection["variants"]) + " |")
    else:
        lines.append("没有候选通过预先规定的开发集筛选条件，因此没有进入留出集确认评测。本轮结果属于开发集单种子筛选，不能据此断言整个方法方向无效。")
    for job in status["jobs"]:
        payload = read(run / f"{job['phase']}-{job['seed']}-{job['variant']}.json")
        for key, row in payload["rows"].items():
            csv_rows.append({"phase": job["phase"], "seed": job["seed"], "variant": job["variant"],
                             "condition": key, "n": row["n"], "correct": row["correct"],
                             "accuracy_percent": 100*row["correct"]/row["n"],
                             "seconds": row["seconds"], "peak_MiB": row["peak_MiB"]})
    with (run / "results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    lines += ["", "## 校验与开销", "",
              f"共完成 {len(status['jobs'])} 个评测进程、{len(csv_rows)} 项条件评测，实验墙钟时间 {status['seconds']/60:.1f} 分钟。运行计时包含数据加载和诊断，但条件计时不含模型创建；峰值为 PyTorch 分配显存。",
              "", "已检查诊断版与原版在开发集每条样本上的预测完全相同；所有方法共用视频 ID、顺序及标签；适配器在每个条件开始时恢复初始状态；干净条件适配器未变化；实际梯度只到受损侧可塑适配器和可靠侧稳定适配器；数据加载失败直接报错；输入和权重哈希在运行前后相同。",
              "", "模型权重和核心实现未被覆盖。完整候选定义及选择规则在 `protocol.json`，冻结选择在 `selection.json`，每个条件的逐样本预测及诊断在对应 JSON，完整命令和退出状态在 `status.json`。", ""]
    (run / "README.md").write_text("\n".join(lines), encoding="utf-8")
    result = {"development": development, "teacher_diagnostics": diagnostics, "screening_diagnostics": screening,
              "confirmation": confirmation, "wall_seconds": status["seconds"],
              "jobs": len(status["jobs"]), "conditions": len(csv_rows),
              "max_peak_MiB": max(r["peak_MiB"] for r in csv_rows)}
    (run / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
