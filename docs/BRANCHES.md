# 分支与实验记录

更新：2026-12-10。用户授权将有效方案发布到 `main`，完整尝试按 `exp_具体内容` 归档。新增P5及状态步长本轮只更新实验分支；37项状态步长矩阵完成并通过无GPU离线审计。roadmap原文及快照留在本地。

| 分支 | 代码修改 | 最终结果与用途 |
| --- | --- | --- |
| [main](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/main) | 四状态双侧适应 `dual_lr4`；后4层校准 LN、音频LR1/视觉LR4；独立运行入口和匹配对照 | 双损：KS50 36.137%、VGGSound 16.217%；KS50六单损三种子 LN 68.264% |
| [exp_baseline_reproduction](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_baseline_reproduction) | 原版 Source/DASP、可移植运行器、严格媒体检查 | 全量六单损：KS50 67.356%、VGGSound 47.390%；保留原默认设置 |
| [exp_token_reliability](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_token_reliability) | Token可靠性选择、评分与作用位置消融；早期适应信号/动力学/配对/融合源码快照 | 46项Token评测；相对LR×4的既有/新增条件增益 +0.011/+0.059pp，区间跨0 |
| [exp_ln_bias_queue](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_ln_bias_queue) | LN尾层更新、末端bias、因果边际队列、梯度归一化 | 17项评测；LN 66.265% vs LR×4 66.232%；Q256 64.391%；无候选晋级 |
| [exp_ln_sets_replay](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_ln_sets_replay) | LN首步1%/3%校准、Top-k/Top-p集合监督、等更新次数历史回放、双损纯前向诊断 | 42项评测；最佳LN/集合/回放 65.495/66.098/66.165%，均低于66.232%对照 |
| [exp_dual_continual](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_dual_continual) | 四状态路由、双侧与KL消融、检测/周期重置、独立校准LN、批大小阈值、状态步长、恢复和审计 | 第三轮69项；P5 47项；状态步长37项完整矩阵：KS50/VGG三种子双损39.282%/17.053%，较旧双侧+2.849/+0.827pp |

## 对照与适用范围

主线中 `dual_lr4` 的可塑末端学习率为4e-4，稳定分支为1e-4；`ln4_p3_modality_lr` 的可塑音频/视觉学习率为1e-4/4e-4，稳定分支为1e-4，LN首步特征位移校准为3%。原版DASP默认仍为1e-4。

双侧方案相对LR×4在KS50六个非对角补充组合 +3.015pp、VGG九组双损 +1.393pp。KS50 LN相对相同模态学习率的无LN对照 +0.418pp，95%视频配对区间[+0.209,+0.621]pp。VGG LN整体区间跨0。双损开发三组合原晋级门槛未通过，完整选型记录保留。

连续流检测重置在KS50未胜过固定周期，VGG相对LR×4 -0.420pp。它与Token、队列、集合监督和回放保留在实验分支用于追溯。

## 名称变更与历史

- `codex/baseline-publication` → `exp_baseline_reproduction`。
- `codex/token-reliability-results-20261204` → `exp_token_reliability`。
- `codex/roadmap-pilot-20261206` → `exp_dual_continual`；前两轮另分为 `exp_ln_bias_queue` 和 `exp_ln_sets_replay`。
- 原本地上游 `main` 工作区另保留为 `exp_upstream_reference`（仅本地），用户未跟踪文件留在原目录；用户仓库的 `main` 在独立 `DASP-main` 工作区整理。

各分支保留基线/早期实验的共同提交历史。阅读当前方向从该分支 `docs/BRANCH_RESULT.md` 开始；历史归档内的旧分支名、“未发布”等文字保持原字节，当前发布状态以本索引和根目录状态为准。

结果目录不做换行转换。`docs/publication-20261207.json`（有新增归档的分支）列出文件SHA、代码来源及省略项；Token旧归档另见 `docs/experiment-publication.json`。数据媒体、权重及运行时PID未发布。

P5与状态步长新增归档分别见`docs/publication-20261210-p5.json`和`docs/publication-20261210-state.json`。后者是无GPU模式的代码/结果收集，清单明确外部媒体缓存未重新校验；roadmap原文省略，本地完整归档保留。
