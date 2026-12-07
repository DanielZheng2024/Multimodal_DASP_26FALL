# Baseline复现

分支：`exp_baseline_reproduction`。发布日期：2026-12-07。

代码修改：Source/DASP算法和默认学习率、媒体检查、运行器与逐条件校验。

最终结果：KS50全量六单损67.356%，VGGSound全量47.390%。

[完整报告](../docs/BASELINE.md) · [所有分支](BRANCHES.md) · [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)

本分支记录已完成实验；完整GPU成绩在发布前取得。本次发布核对代码、结果、计数与SHA，不新增GPU训练。原版baseline默认设置及历史结果字节保持不变。

## 代码入口

- [baseline/run.py](../experiments/baseline/run.py)
- [baseline/verify_results.py](../experiments/baseline/verify_results.py)
