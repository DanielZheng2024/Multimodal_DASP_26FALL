# 最终方法、主线入口与实验结果

2026-12-11：按用户要求，将 `exp_dual_continual` 的最终代码、实验结果与历史合并到main，随后精简主线文件。公共 `final` 配置使用冻结的 `state_plus`，并暴露同轮对照。37项评测已在2026-12-10完成，本次只做CPU离线检查。完整原始归档与研究脚本保存在[固定提交](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a)，主线保留汇总及运行所需文件。

## 最终结果

severity5、seeds1/2/3、每条件重置、batch64、先预测后更新。九双损和六单损分别取均值，准确率为%，增益为百分点。KS50每条件1,968视频，VGGSound每条件1,236视频。

| 数据集 | 方法 | 九双损 | 六单损 |
| --- | --- | ---: | ---: |
| KS50 | 旧双侧 dual_lr4 | 36.433 | 67.742 |
| KS50 | **state_plus** | **39.282** | **68.259** |
| VGGSound | 原版DASP | 13.442 | 45.811 |
| VGGSound | 旧双侧 dual_lr4 | 16.226 | 45.874 |
| VGGSound | size_plus | 16.697 | 46.045 |
| VGGSound | 匹配状态LR、无LN state_no_ln | 16.160 | 45.761 |
| VGGSound | **state_plus** | **17.053** | 46.000 |

相对同轮旧双侧，KS50双损 **+2.849pp [2.433,3.258]**、单损+0.517pp [0.231,0.799]；VGG双损 **+0.827pp [0.530,1.133]**、单损+0.126pp [-0.310,0.575]。VGG匹配状态学习率和阈值后，LN的额外双损贡献+0.893pp [0.611,1.181]。

`state_plus` 是当前完整确认矩阵中双损均值最高的组合。相对 `size_plus`，VGG双损额外+0.357pp的区间[-0.012,0.731]跨0，六单损反而-0.045pp [-0.081,-0.009]；不能将组合收益解释为状态学习率的独立优势。KS50配置与P5 plus相同，本轮是多种子回归。KS50未新增三种子无LN对照，独立LN贡献参考[P5匹配消融](../experiments/P5_FINDINGS_20261209.md)。

severity3/4各seed1，KS50九双损53.946→56.092、46.127→48.566；VGG27.544→29.459、21.530→23.157。VGG相对size_plus在这两种强度的额外增益区间同样跨0。存在单条件负收益与音频单损误判both；固定高音频LR没有本轮确认结果。详细区间、逐种子和负收益见[完整最终报告](../experiments/STATE_FINDINGS_20261210.md)。

确认视频此前已用于探索，severity3/4也做过路由诊断，不能称新盲测。95%区间按视频聚类、bootstrap5000次，将同一视频各条件/种子一起抽样，条件于已观察在线轨迹，未重新适应或做多重比较校正。mixed_domains与B8/16未执行。

## 代码与固定配置

| 部分 | 最终行为 | 实现 |
| --- | --- | --- |
| 源特征路由 | 冻结源LN，绝对clean/audio/video/both象限；单侧绝对受损直接路由，clean象限仍保留原相对冗余回退 | [dasp_plus.py](../experiments/dasp_plus.py) |
| 双损更新 | 同时更新两侧external与末4层LN；internal冻结、无KL；LN按侧首步无标签特征位移3%独立校准 | [dasp_plus.py](../experiments/dasp_plus.py)、[dasp_next.py](../experiments/dasp_next.py) |
| KS50 | external音频1e-4、视觉4e-4，原阈值；与P5 plus一致 | [dasp_state.py](../experiments/dasp_state.py) |
| VGGSound | both态external音频4e-4、视觉1e-4；其他状态恢复1e-4/1e-4；保留Adam状态和LN校准LR | [dasp_state.py](../experiments/dasp_state.py) |
| VGG阈值 | B64只用19个完整干净批标定；20样本尾批沿用原阈值 | [dasp_state.py](../experiments/dasp_state.py) |
| 计分 | 每条件从初始模型重置，先预测后更新；FP16，VGG初始scale4096、KS50为65536 | [evaluate_state.py](../experiments/evaluate_state.py)、[evaluate_phase3.py](../experiments/evaluate_phase3.py) |

原版 `methods/dasp.py` 与 `cfgs/*/dasp.yaml` 默认设置保持原值。算法和评测文件与已完成GPU实验的冻结快照一致，活动文本只允许LF/CRLF差异。主线新增调度层不改损失、学习率或阈值公式。

## 运行

按[Baseline环境与输入](BASELINE.md#环境与输入)准备Linux、Python3.12、PyTorch2.7.0+cu128及匹配依赖、原数据清单与检查点。缺失损坏由冻结数据模块生成，已存在损坏复用；新增图像缓存位于 `cache/phase3-media`。运行入口检查源码、清单、噪声素材和检查点SHA，不需要私有roadmap文件。

```bash
# 只列出最终确认矩阵：标准库即可，无GPU/数据，不创建输出目录。
python experiments/run_validated.py --recipe final --dataset ks50 --dry-run
python experiments/run_validated.py --recipe final --dataset vggsound --dry-run

# 实际评测前在Linux编译历史玻璃模糊内核。
gcc -O3 -shared -fPIC experiments/support/glass_kernel.c -o experiments/support/glass_kernel.so

# 默认severity5，seeds1/2/3，包含同轮对照；输出目录必须全新。
python experiments/run_validated.py --recipe final --dataset ks50 --run-dir logs/final-ks50
python experiments/run_validated.py --recipe final --dataset vggsound --run-dir logs/final-vgg

# 强度扩展默认seed1，VGG包含旧双侧、size_plus与state_plus。
python experiments/run_validated.py --recipe final --dataset vggsound --severity 3 --run-dir logs/final-vgg-s3
```

KS50的final矩阵为旧双侧和state_plus；VGG severity5还包括原版DASP、size_plus及匹配无LN。合计severity5为21项，severity3/4为10项，与已完成的31项确认/扩展一致；六项开发及晋级选择留在[原冻结协议](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a/experiments/STATE_PLAN_20261210.md)，公开入口不重新选型。`--seeds` 可指定其他流顺序，其结果属于新评测。

每项独立进程，目录记录协议、输入SHA、日志及原始预测；`status.json` 的state为complete、各结果complete=true才表示完整结束。历史 `--recipe dual` 和 `--recipe ln` 继续可用，范围与旧成绩见[第三轮主线说明](PHASE3_RESULTS_20261207.md)。

## 证据与本次验证

- [37项完整结果与CPU总审计](../experiments/results/state-step-20261209T165551Z/analysis.json)、[逐条件表](../experiments/results/state-step-20261209T165551Z/results.csv)、[原执行状态](../experiments/results/state-step-20261209T165551Z/status.json)。
- [状态步长发布清单](publication-20261210-state.json)、[P5发布清单](publication-20261210-p5.json)、[冻结运行输入](validated-state-runtime.json)。
- [本次离线验证记录](publication-validation-20261211.json)、[历史主线发布清单](publication-20261207.json)、[合并实验分支第三轮完整清单](publication-20261207-experiments.json)。

```bash
python experiments/verify_publication.py
python experiments/baseline/verify_results.py
```

当前检查核对45份保留证据的SHA、37项结果CSV与统计报告的计数/均值、62项最终运行文件指纹、31项公开确认/扩展矩阵，以及原dual/LN入口与模型边界替身调度。检查不依赖被忽略的本地原始记录。逐样本完整核验的历史记录仍在[合并时校验](publication-validation-20261211.json)，原GPU审计覆盖13,600批、12,539次计划更新、437次LN校准和7,920批实际LR/阈值。当前汇总检查不替代逐样本或bootstrap重算；见[精简后校验](repository-validation-20261211.json)及[证据范围](REPOSITORY_LAYOUT.md)。

本次未启动GPU或重新跑模型，新公共入口尚未整套GPU重跑；无卡收尾未重新读取外部媒体缓存。roadmap原文和快照已停止跟踪并被gitignore排除，历史提交未改写；发布清单解释原完整归档中的省略项，结果文件保持原字节。
