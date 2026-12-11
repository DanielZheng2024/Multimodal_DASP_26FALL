# 双损、校准LN与状态感知步长

来源分支：`exp_dual_continual`，2026-12-11按用户要求合并到 `main`。主线运行入口与当前推荐配置见[VALIDATED_RESULTS](VALIDATED_RESULTS.md)。

新增P5共47项、752条件、893,184实例。KS50统一方案双损38.934%，比旧双侧高2.614pp，95%区间[2.083,3.173]；匹配学习率后的LN贡献为+1.857pp。VGG按实际批大小修复阈值后双损16.748%，比旧双侧+0.530pp但区间跨0；软熵和固定音频LR4因开发门槛失败停止。完整正负结果见[P5报告](../experiments/P5_FINDINGS_20261209.md)。

状态感知步长37项已全部完成，592条件、848,832实例；无GPU重启后只做离线审计与归档。KS50三种子双损39.282%，比旧双侧+2.849pp，[2.433,3.258]；VGG三种子17.053%，+0.827pp，[0.530,1.133]。强度3/4扩展均有双损均值提升。VGG相对size_plus额外+0.357pp的区间跨0，单损小降0.045pp；KS配置等同原plus，不能归因于状态LR。见[最终报告](../experiments/STATE_FINDINGS_20261210.md)、[协议](../experiments/STATE_PLAN_20261210.md)及[历史运行说明](../experiments/RUN_STATE.md)。代码和结果现已并入main，公共入口使用 `--recipe final`。

用户roadmap原文及旧快照保留本地，已停止跟踪并加入gitignore。原始封存清单仍记录完整本地归档；发布省略项见[发布清单](publication-20261210-p5.json)。历史提交未改写。

状态步长最终发布见[publication-20261210-state.json](publication-20261210-state.json)：本地149文件完整性及53份源码快照通过校验，Git省略roadmap原文。按本次只汇总代码和结果的范围，外部图像缓存未重新逐张哈希，清单明确该限制。

## 已发布的第三轮记录（2026-12-07）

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

冻结roadmap原文当前仅保留本地，历史清单中的SHA不变；原工作区链接见[历史链接映射](HISTORICAL_LINKS.md)。
