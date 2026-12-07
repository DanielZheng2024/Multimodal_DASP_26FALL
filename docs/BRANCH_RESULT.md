# 双损、连续流与LN收官

分支：`exp_dual_continual`。发布日期：2026-12-07。

代码修改：四状态阈值和双侧适应；单侧KL消融；因果检测/周期软重置；LN与末端模态学习率；VGG固定迁移；断点恢复、AMP修订、逐批更新和SHA审计。

最终结果：69项、860条件、822,216实例。有效双侧与KS50 LN进入main；VGG LN整体区间跨0；检测重置未优于KS50周期对照，VGG比LR×4低0.420pp。完整失败、重复与负收益条件均在此分支。

[完整报告](../experiments/PHASE3_FINDINGS_20261207.md) · [所有分支](BRANCHES.md) · [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)

本分支记录已完成实验；完整GPU成绩在发布前取得。本次发布核对代码、结果、计数与SHA，不新增GPU训练。原版baseline默认设置及历史结果字节保持不变。

## 代码入口

- [dasp_phase3.py](../experiments/dasp_phase3.py)
- [phase3_data.py](../experiments/phase3_data.py)
- [evaluate_phase3.py](../experiments/evaluate_phase3.py)
- [run_phase3.py](../experiments/run_phase3.py)
- [run_phase3_modality_control.py](../experiments/run_phase3_modality_control.py)
- [run_phase3_vgg_ln.py](../experiments/run_phase3_vgg_ln.py)
- [phase3_amp_entry.py](../experiments/phase3_amp_entry.py)
- [audit_phase3.py](../experiments/audit_phase3.py)
- [archive_phase3.py](../experiments/archive_phase3.py)

冻结roadmap保留用户原文与SHA；其中的原工作区链接见[历史链接映射](HISTORICAL_LINKS.md)。
