# LN、偏置与边际队列

分支：`exp_ln_bias_queue`。发布日期：2026-12-07。

代码修改：后4层LN、末端bias、Q256因果边际与归一化梯度，以及LN/可塑特征位移诊断。

最终结果：9项开发+8项长流，111条件、55,278实例。LN最佳66.265%比LR×4高0.033pp；Q256 64.391%低1.841pp，无候选晋级。

[完整报告](../experiments/ROADMAP_FINDINGS_20261206.md) · [所有分支](BRANCHES.md) · [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)

本分支记录已完成实验；完整GPU成绩在发布前取得。本次发布核对代码、结果、计数与SHA，不新增GPU训练。原版baseline默认设置及历史结果字节保持不变。

## 代码入口

- [dasp_roadmap.py](../experiments/dasp_roadmap.py)
- [ks50_roadmap.py](../experiments/ks50_roadmap.py)
- [run_ks50_roadmap.py](../experiments/run_ks50_roadmap.py)
- [smoke_ks50_roadmap.py](../experiments/smoke_ks50_roadmap.py)
- [summarize_ks50_roadmap.py](../experiments/summarize_ks50_roadmap.py)

冻结roadmap保留用户原文与SHA；其中的原工作区链接见[历史链接映射](HISTORICAL_LINKS.md)。
