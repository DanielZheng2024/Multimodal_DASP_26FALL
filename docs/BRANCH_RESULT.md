# Token可靠性及早期探索

分支：`exp_token_reliability`。发布日期：2026-12-07。

代码修改：Token评分、作用位置和随机/统一降权对照；此前阈值、KL、融合、适配器、配对等尝试以原始源码快照保存。

最终结果：46项Token评测；既有/新增条件相对LR×4 +0.011/+0.059pp，区间跨0，未成为主线方法。

[完整报告](../docs/EXPERIMENTS.md) · [所有分支](BRANCHES.md) · [主线有效方案](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/main/docs/VALIDATED_RESULTS.md)

本分支记录已完成实验；完整GPU成绩在发布前取得。本次发布核对代码、结果、计数与SHA，不新增GPU训练。原版baseline默认设置及历史结果字节保持不变。

## 代码入口

- [ks50_tokens.py](../experiments/ks50_tokens.py)
- [run_ks50_tokens.py](../experiments/run_ks50_tokens.py)
- [smoke_ks50_tokens.py](../experiments/smoke_ks50_tokens.py)
- [summarize_ks50_tokens.py](../experiments/summarize_ks50_tokens.py)
