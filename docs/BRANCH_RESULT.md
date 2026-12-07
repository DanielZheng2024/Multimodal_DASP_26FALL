# 校准LN、集合监督与回放

分支：`exp_ln_sets_replay`。发布日期：2026-12-07。

代码修改：4/8/11层LN按模态校准首步1%/3%；Top-5/Top-p/软加权/条件熵；等步数回放；九种双损纯前向路由诊断。

最终结果：26项开发+16项长流，278条件、138,444实例。最佳LN65.495%、集合66.098%、历史回放66.165%，均低于LR×4的66.232%。

[完整报告](../experiments/ROADMAP_NEXT_FINDINGS_20261206.md) · [所有分支](BRANCHES.md) · [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)

本分支记录已完成实验；完整GPU成绩在发布前取得。本次发布核对代码、结果、计数与SHA，不新增GPU训练。原版baseline默认设置及历史结果字节保持不变。

## 代码入口

- [dasp_next.py](../experiments/dasp_next.py)
- [ks50_next.py](../experiments/ks50_next.py)
- [run_ks50_next_v2.py](../experiments/run_ks50_next_v2.py)
- [audit_ks50_next.py](../experiments/audit_ks50_next.py)
- [diagnose_dual_redundancy.py](../experiments/diagnose_dual_redundancy.py)

冻结roadmap保留用户原文与SHA；其中的原工作区链接见[历史链接映射](HISTORICAL_LINKS.md)。
