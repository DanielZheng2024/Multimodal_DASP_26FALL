# Multimodal_DASP_26FALL — Token可靠性及早期探索

当前分支：`exp_token_reliability`。

Token评分、作用位置和随机/统一降权对照；此前阈值、KL、融合、适配器、配对等尝试以原始源码快照保存。

**最终结果：** 46项Token评测；既有/新增条件相对LR×4 +0.011/+0.059pp，区间跨0，未成为主线方法。

- [代码修改与最终结果](docs/BRANCH_RESULT.md)
- [完整实验报告](docs/EXPERIMENTS.md)
- [各个exp_分支](docs/BRANCHES.md)
- [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)
- [项目状态及历史记录](PROJECT_STATE.md)
- [Baseline环境与运行](docs/BASELINE.md)
- [原作者文档与论文引用](docs/UPSTREAM_README.md)

基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原作者历史与默认baseline设置。结果来自已完成的GPU实验；本次发布校验源码、归档SHA与结果记录。新评测使用新的输出目录，媒体和检查点按原作者说明另行准备。
