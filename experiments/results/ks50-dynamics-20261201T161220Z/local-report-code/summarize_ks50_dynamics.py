"""Summarize second-round diagnoses, fixed trials, and paired confirmations."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

NAMES = {
    "baseline": "原版 DASP", "control": "未改算法的记录对照",
    "audio_div_0": "仅音频受损时关闭多样性项",
    "audio_div_05": "仅音频受损时多样性权重减半",
    "global_div_05": "全局多样性权重减半",
    "ema_div_05": "类别边际 EMA，β=0.5",
    "ema_div_09": "类别边际 EMA，β=0.9",
    "plastic_lr2": "仅可塑适配器学习率 ×2",
    "plastic_lr4": "仅可塑适配器学习率 ×4",
    "global_lr2": "全部适配器学习率 ×2",
    "linear_calibrated": "线性瓶颈，按特征步长校准学习率",
    "relu_calibrated": "ReLU 瓶颈，按特征步长校准学习率",
    "cap_off": "不限制幅度，学习率×4对照", "cap_006": "特征步长上限6%",
    "cap_010": "特征步长上限10%", "cap_014": "特征步长上限14%",
}
CONDITIONS = {"video_gaussian": "画面高斯", "audio_gaussian": "音频高斯",
              "video_glass": "画面玻璃模糊", "audio_traffic": "音频车流",
              "video_fog": "画面雾化", "audio_rain": "音频雨声", "clean": "干净"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def paired(run, variant, ids, reference_directory=None, reference_variant="baseline"):
    all_differences, gains, bases, candidates, clean, times = [], [], [], [], [], []
    per_condition = {k: [] for k in CONDITIONS}
    early, late = [], []
    for seed in (1, 2, 3):
        base = read((reference_directory or run) / f"holdout-{seed}-{reference_variant}.json")
        candidate = read(run / f"holdout-{seed}-{variant}.json")
        bases.append(100*base["summary"]["corrupt_mean"])
        candidates.append(100*candidate["summary"]["corrupt_mean"])
        gains.append(candidates[-1]-bases[-1])
        clean.append(100*(candidate["summary"]["clean"]-base["summary"]["clean"]))
        times.append(candidate["summary"]["seconds"]/base["summary"]["seconds"])
        for condition in CONDITIONS:
            a, b = base["rows"][condition], candidate["rows"][condition]
            assert a["ids"] == b["ids"] and a["labels"] == b["labels"]
            d = [int(bp == y)-int(ap == y) for ap, bp, y in zip(a["predictions"],b["predictions"],a["labels"])]
            per_condition[condition].append(100*float(np.mean(d)))
            if condition != "clean":
                mapping = dict(zip(a["ids"],d))
                all_differences.append([mapping[i] for i in ids])
                early.append(100*float(np.mean(d[:512])))
                late.append(100*float(np.mean(d[512:])))
    per_video = 100*np.mean(all_differences,axis=0)
    rng = np.random.default_rng(20261202)
    boot = np.empty(5000)
    for start in range(0,5000,100):
        boot[start:start+100] = per_video[rng.integers(0,len(ids),(100,len(ids)))].mean(1)
    return {"baseline_percent": float(np.mean(bases)), "candidate_percent": float(np.mean(candidates)),
            "gain_pp": float(np.mean(gains)), "seed_gains_pp": gains,
            "paired_video_95ci_pp": np.quantile(boot,[.025,.975]).tolist(),
            "clean_gain_pp": float(np.mean(clean)), "runtime_ratio": float(np.mean(times)),
            "early_8_batches_gain_pp": float(np.mean(early)), "later_batches_gain_pp": float(np.mean(late)),
            "condition_gains_pp": {k:float(np.mean(v)) for k,v in per_condition.items()}}


def main(directory):
    run = Path(directory).resolve()
    status, protocol, selection = [read(run/name) for name in ("status.json","protocol.json","selection.json")]
    assert status["state"] == "complete" and status["hashes_reverified"]
    probe_status = read(run / "probe-v2/probe-status.json")
    assert probe_status["state"] == "complete"
    probes = {name:read(run / "probe-v2" / f"probe-{name}.json")
              for name in ("baseline","plastic_linear384","plastic_relu384")}
    assert all(r["prediction_mismatches"] == 0 for p in probes.values() for r in p["rows"].values())
    development = {name:read(run/f"dev-1-{name}.json") for name in protocol['variants']}
    reference = development["baseline"]
    for data in development.values():
        assert data["trainable_params"] == reference["trainable_params"] == 1277952
        for key,row in data["rows"].items():
            assert row["ids"] == reference["rows"][key]["ids"]
            assert row["labels"] == reference["rows"][key]["labels"]
    baseline = reference["summary"]["corrupt_mean"]
    lines = ["# Kinetics50 单模态受损：第二轮诊断与实验", "",
             "## 为什么上一轮没有收益", "",
             "1. 教师的新增纠错信息有限。第一轮开发记录中，通过筛选的教师有198个错误条件-样本实例，其中185个也被联合预测答错；教师正确而联合预测错误的实例为26个，反向情况为13个。教师与学生错误高度重合，直接模仿还可能压制另一模态的信息。这里统计的是重复损坏条件下的实例，不是198个不同视频。",
             "2. 硬筛选改变了适应方向。以下用开发标签计算CE梯度作诊断参考；诊断梯度不会写入参数.grad，真正更新始终只使用原版无标签损失。过滤掉高熵样本后，六种条件的组合梯度与CE梯度的平均余弦均降低，雾化下降尤为明显。该局部诊断支持‘丢掉了有用的适应信号’，但不能独立证明后续测试准确率。",
             "3. 参数量相同不意味着每步特征更新相同。线性瓶颈的首步特征变化只有原版约39%–46%。上轮统一学习率比较混合了结构与优化速度的影响。本轮按六种条件首批的无标签特征变化比值的几何平均，分别把线性和ReLU瓶颈的可塑学习率乘2.411656和3.254421，再做对照。",
             "4. 开发流每条件只有8个批次，短流上的收益不能反映长流的累积影响。因此本轮对通过开发筛选的方案在31批次的既有留出流上验证，并分别记录前8批和后续批次收益。", "",
             "## 梯度诊断", "",
             "正余弦表示局部梯度方向与降低正确标签交叉熵相符；负余弦不等于该损失应被删除，因为多个梯度的组合还会改变方向。这里只用于开发分析，方法在线阶段不接收标签。", "",
             "| 条件 | 原组合与CE余弦 | 筛选后组合与CE余弦 | 多样性项与CE余弦 |",
             "|---|---:|---:|---:|"]
    diagnostics = {}
    for key,row in probes["baseline"]["rows"].items():
        if key == "clean":continue
        batches = [b for b in row["batches"] if b["routed"]]
        keys = ("total_vs_ce_cosine","filtered_total_vs_ce_cosine","diversity_vs_ce_cosine")
        values = [float(np.mean([b[k] for b in batches])) for k in keys]
        assert np.isfinite(values).all()
        diagnostics[key] = dict(zip(keys,values))
        lines.append(f"| {CONDITIONS[key]} | {values[0]:.3f} | {values[1]:.3f} | {values[2]:.3f} |")
    lines += ["", "诊断版本说明：初版分项梯度探针发生混合精度溢出，且结构长轨迹出现一次预测差异，未用于结论。最终引用 `probe-v2`：仅降低诊断梯度的计算尺度，实际优化器GradScaler不变；原版完整开发轨迹及结构对照首批的预测都与此前记录逐条一致。结构只用首批作特征步长测量。", "",
              "## 新改动及实验协议", "",
              "保持原权重、数据、batch=64、每域重置和每批一步更新。开发集498视频、种子1；既有留出集1,968视频、种子1/2/3。适应只读当前输入及模型输出。按被诊断受损的模态改变损失时，使用DASP冗余门控结果，不读取真实损坏类别。所有方案可训练参数数相同。",
              "", "- 损失对照：仅音频被判受损时减弱/关闭多样性项；另测全局减半。",
              "- 平滑类别统计：用EMA平滑类别边际概率，同时保留当前批边际的梯度尺度；每域清空历史。",
              "- 步长对照：只提高可塑分支学习率×2/×4，以及全部适配器×2。",
              "- 结构复查：使用无标签首步特征变化量校准线性和ReLU瓶颈的学习率，稳定分支不变。",
              "", "预先规定：开发均值至少+0.2个百分点且干净下降不超过1个百分点才过线；最多确认一个简单调参对照和一个机制方案。机制方案过线时也保留最佳简单调参对照，防止把步长收益误归因于结构。进入留出后不再调参。既有留出集此前用过，本轮不将其称为全新盲测集。", "",
              "## 开发结果", "", "| 方案 | 六项均值 % | 增益（百分点） | 干净 % |", "|---|---:|---:|---:|"]
    for name,data in development.items():
        s = data["summary"]
        lines.append(f"| {NAMES[name]} | {100*s['corrupt_mean']:.3f} | {100*(s['corrupt_mean']-baseline):+.3f} | {100*s['clean']:.3f} |")
    confirmation = {}
    lines += ["", "## 三种子留出确认", ""]
    if selection["variants"]:
        lines += ["区间按视频ID配对重采样5,000次，同一视频的六种损坏和三个种子一起保留。区间反映此评测样本上的不确定性。", "",
                  "| 方案 | 原版 % | 方法 % | 增益（百分点） | 各种子增益 | 95%区间 | 干净变化（百分点） |",
                  "|---|---:|---:|---:|---|---|---:|"]
        for name in selection["variants"]:
            s = paired(run,name,selection["splits"]["holdout"])
            confirmation[name] = s
            low, high = s["paired_video_95ci_pp"]
            seeds = " / ".join(f"{x:+.3f}" for x in s["seed_gains_pp"])
            lines.append(f"| {NAMES[name]} | {s['baseline_percent']:.3f} | {s['candidate_percent']:.3f} | {s['gain_pp']:+.3f} | {seeds} | [{low:+.3f}, {high:+.3f}] | {s['clean_gain_pp']:+.3f} |")
        lines += ["", "| 条件 | " + " | ".join(NAMES[n] for n in confirmation) + " |",
                  "|---|" + "---:|"*len(confirmation)]
        for condition in CONDITIONS:
            lines.append("| " + CONDITIONS[condition] + " | " + " | ".join(
                f"{s['condition_gains_pp'][condition]:+.3f}" for s in confirmation.values()) + " |")
        lines += ["", "| 方案 | 前8批增益（百分点） | 后续批增益（百分点） | 评测时间/原版 |", "|---|---:|---:|---:|"]
        for name,s in confirmation.items():
            lines.append(f"| {NAMES[name]} | {s['early_8_batches_gain_pp']:+.3f} | {s['later_batches_gain_pp']:+.3f} | {s['runtime_ratio']:.2f} |")
    else:
        lines.append("没有候选达到预先规定的开发筛选标准，未进入留出确认。")
    cap_result = {}
    cap_directory = run/'feature-cap'
    if (cap_directory/'status.json').exists() and read(cap_directory/'status.json')['state']=='complete':
        cap_selection = read(cap_directory/'selection.json')
        cap_protocol = read(cap_directory/'protocol.json')
        cap_development = {name:read(cap_directory/f'dev-1-{name}.json') for name in cap_protocol['variants']}
        strong = development['plastic_lr4']['summary']['corrupt_mean']
        lines += ['', '## 追加：限制特征更新幅度', '',
                  '候选上限6%、10%、14%及选择规则在读取本轮留出成绩前记录于 `feature-cap/preregistered.json`。保持可塑学习率×4，只缩小受损侧可塑适配器的Adam参数增量，使当前输入的token特征相对变化不超过上限；稳定分支和Adam动量不改。这里的参考是当前受损输入的适配前特征，没有读取对应干净样本。', '',
                  '选择要求：开发均值比原版至少高0.2个百分点，并比学习率×4至少高0.1个百分点，才进入固定三种子确认。', '',
                  '| 方案 | 开发均值 % | 相对原版（百分点） | 相对×4（百分点） | 更新中触发限制的比例 % |',
                  '|---|---:|---:|---:|---:|']
        cap_result['development']={}
        for name,payload in cap_development.items():
            score=payload['summary']['corrupt_mean']
            batches=[b for k,r in payload['rows'].items() if k!='clean' for b in r['batches'] if 'clipped' in b]
            fraction=float(np.mean([b['clipped'] for b in batches])) if batches else 0.0
            cap_result['development'][name]={**payload['summary'],'clipped_fraction':fraction}
            lines.append(f"| {NAMES[name]} | {100*score:.3f} | {100*(score-baseline):+.3f} | {100*(score-strong):+.3f} | {100*fraction:.1f} |")
        cap_result['confirmation']={}
        if cap_selection['variants']:
            lines += ['', '| 方案 | 留出均值 % | 相对原版（百分点） | 相对×4（百分点） | 相对×4的95%区间 |', '|---|---:|---:|---:|---|']
            for name in cap_selection['variants']:
                a=paired(cap_directory,name,selection['splits']['holdout'],run,'baseline')
                b=paired(cap_directory,name,selection['splits']['holdout'],run,'plastic_lr4')
                cap_result['confirmation'][name]={'vs_original':a,'vs_lr4':b}
                low,high=b['paired_video_95ci_pp']
                lines.append(f"| {NAMES[name]} | {a['candidate_percent']:.3f} | {a['gain_pp']:+.3f} | {b['gain_pp']:+.3f} | [{low:+.3f}, {high:+.3f}] |")
        else:
            lines += ['', '没有幅度限制候选超过预先规定的强对照门槛，因此未为它们增加留出评测。']
    full = {}
    full_status = read(run/'full-status.json')
    assert full_status['state'] in ('complete', 'paused'), 'Full checks are still active'
    cap_status = read(cap_directory/'status.json')
    assert cap_status['state'] == 'complete' and cap_status['hashes_reverified']
    for f in sorted(run.glob('full-1-*.json')):
        if '.partial.' in f.name:continue
        p = read(f)
        assert p['complete']
        full[p['variant']] = p
    for f in sorted(cap_directory.glob('full-1-*.json')):
        if '.partial.' in f.name:continue
        p=read(f)
        assert p['complete']
        full[p['variant']]=p
    migration_directory = run/'migration-check'
    migration_status = None
    if (migration_directory/'status.json').exists():
        migration_status = read(migration_directory/'status.json')
        assert migration_status['state']=='complete', 'Post-migration baseline is still active'
        fresh = read(migration_directory/'full-1-baseline.json')
        assert fresh['complete']
        full['baseline'] = fresh
    if full:
        lines += ["", "## 全量复测", "", "全量含开发和留出视频，共2,466个；种子1。用于与原有全量baseline直接比较，不作为额外独立验证。", "",
                  "| 方案 | 六项均值 % | 相对原版（百分点） | 干净 % |", "|---|---:|---:|---:|"]
        full_baseline = full['baseline']['summary']['corrupt_mean']
        for name,p in full.items():
            lines.append(f"| {NAMES[name]} | {100*p['summary']['corrupt_mean']:.3f} | {100*(p['summary']['corrupt_mean']-full_baseline):+.3f} | {100*p['summary']['clean']:.3f} |")
        if migration_status:
            compare = read(migration_directory/'comparison.json')
            flips = sum(v['baseline_prediction_mismatches'] for v in compare.values())
            lines += ['', f'全量表使用迁移后重新评测的原版对照。学习率×4重跑时，车流条件较中断前多答对1个视频，因此补做同环境对照。迁移前后原版共有{flips}个条件-视频实例的预测不同；逐条件差异保存在`migration-check/comparison.json`。原先完整baseline和中断候选日志均保留，未覆盖。']
        if len(full) > 1:
            lines += ['', '| 条件 | 原版 % | ' + ' | '.join(NAMES[n]+' % / 增益（百分点）' for n in full if n!='baseline') + ' |',
                      '|---|---:|' + '---:|'*(len(full)-1)]
            for condition in CONDITIONS:
                r = full['baseline']['rows'][condition]
                a = r['correct']/r['n']
                values=[]
                for name,p in full.items():
                    if name=='baseline':continue
                    c=p['rows'][condition]
                    assert r['ids']==c['ids'] and r['labels']==c['labels']
                    b=c['correct']/c['n']
                    values.append(f'{100*b:.3f} / {100*(b-a):+.3f}')
                lines.append(f'| {CONDITIONS[condition]} | {100*a:.3f} | ' + ' | '.join(values) + ' |')
    if full_status['state'] == 'paused':
        lines += ['', '用户要求服务器关机前暂停。原版全量baseline已完成，学习率×4的全量进程已停止，部分日志保留为`.partial.json`，未纳入成绩。主实验及特征限幅开发实验均已完成，三种子留出结论有效。']
    lines += ['', '## 判断与下一步方向', '',
              '学习率×4是本轮应保留的强对照：它属于优化超参数改进，尚不足以单独作为新方法贡献。保留原版默认实现，后续机制需要超过这个强对照。', '',
              '1. 优先考虑模态分别控制更新强度。×4的留出收益来自三种画面受损，三种音频受损都略退步。下一轮可由原版冗余门控决定音频/画面各自的可塑步长；不向方法输入真实受损类别。用新开发方案固定超参数后再确认，避免围绕现有留出成绩反复调参。',
              '2. 研究随时间变化的更新强度。×4的收益集中在前8批，校准ReLU在后续批次转差，说明需要同时衡量适应速度和长期稳定性。可比较预先固定的衰减计划与基于无标签预测漂移的自适应计划；报告前段、后段和全程成绩，并将固定×4作为必要对照。',
              '3. 若继续研究样本可靠性，优先设计连续权重而非直接删除高熵样本，且需让可靠性信号提供额外信息。当前弱视图只排除3个额外条件-视频实例；直接复制可靠侧预测也很少纠正联合预测的独有错误。可使用音频/画面的合理增强检验一致性，再与不筛选及同算力对照比较。',
              '4. 在形成方法结论前补充不同损坏强度、未调参损坏类型和不同流顺序。现有498视频开发流与1,968视频留出流长度差异较大，二者都来自同一套六种最高强度损坏；本轮不能据此宣称跨损坏或跨数据集泛化。', '',
              '以上为后续方向，本轮没有按留出结果继续搜索这些方案。']
    rows = []
    for f in sorted(list(run.glob('*.json'))+list(cap_directory.glob('*.json'))+list(migration_directory.glob('*.json'))):
        if not f.name.startswith(('dev-','holdout-','full-')) or '.partial.' in f.name:continue
        d = read(f)
        if not d.get('complete'):continue
        for key,r in d['rows'].items():
            rows.append({'phase':d['phase'],'seed':d['seed'],'variant':d['variant'],'condition':key,
                         'result_file':str(f.relative_to(run)),
                         'n':r['n'],'correct':r['correct'],'accuracy_percent':100*r['correct']/r['n'],
                         'seconds':r['seconds'],'peak_MiB':r['peak_MiB']})
    with (run/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    full_seconds = full_status.get('seconds', sum(j.get('seconds',0) for j in full_status['jobs'] if j['state']=='complete'))
    migration_seconds = migration_status['seconds'] if migration_status else 0.0
    compute_seconds = status['seconds'] + cap_status['seconds'] + full_seconds + migration_seconds
    job_count = sum(sum(j['state']=='complete' for j in s['jobs']) for s in (status,cap_status,full_status))
    if migration_status:job_count += len(migration_status['jobs'])
    lines += ["", "## 记录与检查", "",
              f"主实验完成{len(status['jobs'])}个评测进程，墙钟时间{status['seconds']/60:.1f}分钟；幅度限制实验{cap_status['seconds']/60:.1f}分钟，已完成的全量复测{full_seconds/60:.1f}分钟，迁移后的原版复核{migration_seconds/60:.1f}分钟。共完成{job_count}个进程、{compute_seconds/60:.1f}分钟，未计中断任务、梯度诊断、排队及分析时间。GPU为单张RTX 4090，评测记录的峰值CUDA allocated显存为{max(r['peak_MiB'] for r in rows):.1f}MiB，不含CUDA上下文等非PyTorch分配。",
              "", "所有预测有限、读取无回退，视频ID和顺序一致，每域恢复适配器，干净条件未更新参数；原版与记录对照逐条预测一致。代码、权重和清单的哈希在主实验结束后复核通过。",
              "", "代码入口为 `experiments/ks50_dynamics.py`，运行器为 `experiments/run_ks50_dynamics.py`。原版方法未修改。完整方案、命令、冻结选择和逐样本结果分别保存在 `protocol.json`、`status.json`、`selection.json` 及各任务JSON。", ""]
    (run/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    result={'development':{k:v['summary'] for k,v in development.items()},'diagnostics':diagnostics,
            'confirmation':confirmation,'feature_cap':cap_result,'full':{k:v['summary'] for k,v in full.items()},
            'wall_seconds':status['seconds'],'evaluation_stage_seconds':compute_seconds,'evaluation_jobs':job_count,'full_state':full_status['state'],
            'full_baseline_reference':'migration-check/full-1-baseline.json' if migration_status else 'full-1-baseline.json',
            'rows':len(rows),'max_peak_MiB':max(r['peak_MiB'] for r in rows)}
    (run/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main(sys.argv[1])
