# Multimodal_DASP_26FALL — 双损、连续流与LN收官

当前分支：`exp_dual_continual`。

四状态阈值和双侧适应；单侧KL消融；因果检测/周期软重置；LN与末端模态学习率；VGG固定迁移；断点恢复、AMP修订、逐批更新和SHA审计。

**最终结果：** 69项、860条件、822,216实例。有效双侧与KS50 LN进入main；VGG LN整体区间跨0；检测重置未优于KS50周期对照，VGG比LR×4低0.420pp。完整失败、重复与负收益条件均在此分支。

- [代码修改与最终结果](docs/BRANCH_RESULT.md)
- [完整实验报告](experiments/PHASE3_FINDINGS_20261207.md)
- [各个exp_分支](docs/BRANCHES.md)
- [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)
- [项目状态及历史记录](PROJECT_STATE.md)
- [Baseline环境与运行](docs/BASELINE.md)
- [原作者文档与论文引用](docs/UPSTREAM_README.md)

基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原作者历史与默认baseline设置。结果来自已完成的GPU实验；本次发布校验源码、归档SHA与结果记录。新评测使用新的输出目录，媒体和检查点按原作者说明另行准备。
