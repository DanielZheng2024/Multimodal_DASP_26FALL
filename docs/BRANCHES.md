# 分支与实验记录

更新：2026-12-11。用户授权将最强实验分支和最终方法合并到 `main`；`exp_dual_continual` 的P5及状态步长代码、完整结果和历史已并入主线。37项最终矩阵完成并通过无GPU离线审计。roadmap原文及快照留在本地。

随后按用户要求精简main：只跟踪运行代码和紧凑证据，完整原始归档与研究脚本仍在[清理前固定提交](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a)及下表实验分支。当前main入口见[最终方法](VALIDATED_RESULTS.md)，文件范围见[整理说明](REPOSITORY_LAYOUT.md)。

| 分支 | 代码修改 | 最终结果与用途 |
| --- | --- | --- |
| [main](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/main) | 最终 `state_plus` 组合、独立校准LN、VGG批大小阈值/双损态音频LR；公共 `final` 入口与匹配对照；保留旧dual/LN入口 | severity5三种子九双损：KS50 **39.282%**、VGG **17.053%**；相对同轮旧双侧+2.849/+0.827pp |
| [exp_baseline_reproduction](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_baseline_reproduction) | 原版 Source/DASP、可移植运行器、严格媒体检查 | 全量六单损：KS50 67.356%、VGGSound 47.390%；保留原默认设置 |
| [exp_token_reliability](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_token_reliability) | Token可靠性选择、评分与作用位置消融；早期适应信号/动力学/配对/融合源码快照 | 46项Token评测；相对LR×4的既有/新增条件增益 +0.011/+0.059pp，区间跨0 |
| [exp_ln_bias_queue](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_ln_bias_queue) | LN尾层更新、末端bias、因果边际队列、梯度归一化 | 17项评测；LN 66.265% vs LR×4 66.232%；Q256 64.391%；无候选晋级 |
| [exp_ln_sets_replay](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_ln_sets_replay) | LN首步1%/3%校准、Top-k/Top-p集合监督、等更新次数历史回放、双损纯前向诊断 | 42项评测；最佳LN/集合/回放 65.495/66.098/66.165%，均低于66.232%对照 |
| [exp_dual_continual](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_dual_continual) | 四状态路由、双侧与KL消融、检测/周期重置、独立校准LN、批大小阈值、状态步长、恢复和审计 | 第三轮69项；P5 47项；状态步长37项完整矩阵：KS50/VGG三种子双损39.282%/17.053%，较旧双侧+2.849/+0.827pp |

## 对照与适用范围

主线最终组合：KS50音频/视觉external学习率1e-4/4e-4，与P5 plus一致；VGG仅源特征both态采用4e-4/1e-4，其他状态1e-4/1e-4。后4层LN首步特征位移按侧独立校准3%。VGG的 `size_plus` 和匹配 `state_no_ln` 对照一并提供；相对size_plus的额外双损增益区间跨0。完整结果见[当前主线方案](VALIDATED_RESULTS.md)。原版DASP默认仍为1e-4。

历史第三轮双侧方案相对LR×4在KS50六个非对角补充组合 +3.015pp、VGG九组双损 +1.393pp。旧KS50 LN相对相同模态学习率无LN对照 +0.418pp；当时VGG LN整体区间跨0。历史阶段与当前组合的对照、条件集合分别报告，见[第三轮结果](PHASE3_RESULTS_20261207.md)。

连续流检测重置在KS50未胜过固定周期，VGG相对LR×4 -0.420pp。它与Token、队列、集合监督和回放均作为历史尝试归档，未加入公共final配置。

## 名称变更与历史

- `codex/baseline-publication` → `exp_baseline_reproduction`。
- `codex/token-reliability-results-20261204` → `exp_token_reliability`。
- `codex/roadmap-pilot-20261206` → `exp_dual_continual`；前两轮另分为 `exp_ln_bias_queue` 和 `exp_ln_sets_replay`。
- 原本地上游 `main` 工作区另保留为 `exp_upstream_reference`（仅本地），用户未跟踪文件留在原目录；用户仓库的 `main` 在独立 `DASP-main` 工作区整理。

各分支保留基线/早期实验的共同提交历史。实验分支从各自 `docs/BRANCH_RESULT.md` 开始阅读，main从 `docs/VALIDATED_RESULTS.md` 开始；历史归档内的旧分支名、“未发布”等文字保持原字节，当前发布状态以本索引和根目录状态为准。

结果目录不做换行转换。原主线子集清单保留为 `docs/publication-20261207.json`，合并实验分支的完整第三轮清单另存为 `docs/publication-20261207-experiments.json`，两者原字节不变；Token旧归档另见 `docs/experiment-publication.json`。数据媒体、权重及运行时PID未发布。

P5与状态步长新增归档分别见`docs/publication-20261210-p5.json`和`docs/publication-20261210-state.json`。后者是无GPU模式的代码/结果收集，清单明确外部媒体缓存未重新校验；roadmap原文省略，本地完整归档保留。
