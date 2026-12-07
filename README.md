# Multimodal_DASP_26FALL — 校准LN、集合监督与回放

当前分支：`exp_ln_sets_replay`。

4/8/11层LN按模态校准首步1%/3%；Top-5/Top-p/软加权/条件熵；等步数回放；九种双损纯前向路由诊断。

**最终结果：** 26项开发+16项长流，278条件、138,444实例。最佳LN65.495%、集合66.098%、历史回放66.165%，均低于LR×4的66.232%。

- [代码修改与最终结果](docs/BRANCH_RESULT.md)
- [完整实验报告](experiments/ROADMAP_NEXT_FINDINGS_20261206.md)
- [各个exp_分支](docs/BRANCHES.md)
- [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)
- [项目状态及历史记录](PROJECT_STATE.md)
- [Baseline环境与运行](docs/BASELINE.md)
- [原作者文档与论文引用](docs/UPSTREAM_README.md)

基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原作者历史与默认baseline设置。结果来自已完成的GPU实验；本次发布校验源码、归档SHA与结果记录。新评测使用新的输出目录，媒体和检查点按原作者说明另行准备。
