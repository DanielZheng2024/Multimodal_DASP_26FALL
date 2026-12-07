# Multimodal_DASP_26FALL — LN、偏置与边际队列

当前分支：`exp_ln_bias_queue`。

后4层LN、末端bias、Q256因果边际与归一化梯度，以及LN/可塑特征位移诊断。

**最终结果：** 9项开发+8项长流，111条件、55,278实例。LN最佳66.265%比LR×4高0.033pp；Q256 64.391%低1.841pp，无候选晋级。

- [代码修改与最终结果](docs/BRANCH_RESULT.md)
- [完整实验报告](experiments/ROADMAP_FINDINGS_20261206.md)
- [各个exp_分支](docs/BRANCHES.md)
- [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)
- [项目状态及历史记录](PROJECT_STATE.md)
- [Baseline环境与运行](docs/BASELINE.md)
- [原作者文档与论文引用](docs/UPSTREAM_README.md)

基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原作者历史与默认baseline设置。结果来自已完成的GPU实验；本次发布校验源码、归档SHA与结果记录。新评测使用新的输出目录，媒体和检查点按原作者说明另行准备。
