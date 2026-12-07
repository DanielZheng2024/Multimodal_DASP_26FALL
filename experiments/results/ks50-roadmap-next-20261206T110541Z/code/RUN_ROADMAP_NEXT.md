# 运行新版 P1–P4 实验

使用服务器现有环境 `/workspace/DASP/.venv/bin/python`。协议与固定矩阵见 [ROADMAP_NEXT_PLAN.md](ROADMAP_NEXT_PLAN.md)，方法位于 [dasp_next.py](dasp_next.py)。

在服务器独立实验目录中，新建一个结果目录后依次运行：

```bash
cd /workspace/DASP-roadmap-20261206
RUN="/workspace/DASP-roadmap-20261206/logs/ks50-roadmap-next-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/diagnose_dual_redundancy.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/smoke_ks50_next.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/run_ks50_next_v2.py "$RUN"
```

控制器冻结代码、数据划分、权重指纹和选型规则，然后运行26组开发评测、候选集合离线诊断、三组候选及各自对照的两种顺序长流测试。只有同时通过开发和长流门槛的候选才进入既有留出集三种子确认。

集合诊断读取正常评测已经计算的源教师输出和当前批次更新前预测，随后在CPU执行集合重排。它要求全部预测与正式×4评测逐条一致，并保存两组logits供复核。随机Top-5诊断使用独立CPU生成器；在线随机集合对照使用独立CUDA生成器。

`status.json`记录进度，`exit-code=0`、`state=complete`及完整的`summary.json`共同表示结束。逐条件结果在`results.csv`，选择依据在`selection.json`，逐样本预测和逐批更新记录在各项JSON，冻结实现保存在`code/`。

## 2026-12-06 运行恢复记录

`ks50-roadmap-next-20261206T110541Z`最初使用`run_ks50_next.py`。26组开发全部完成后，审计发现旧离线诊断的额外教师前向版本有1/2,988条受损预测与正式×4不同，控制器按协议停止。

恢复使用`run_ks50_next_resume.py`和`diagnose_candidate_sets_capture.py`，复用已完成的26项正式评测，严格保持方法、评测器、超参数和选择规则。新的观察式诊断达到逐条一致后恢复长流任务。失败状态、旧诊断、旧诊断笔记均带`attempt1`后缀保留，修正依据及新增脚本哈希在`recovery-protocol.json`。当前标准诊断文件为`candidate-reranking.json`，与`candidate-reranking-corrected.json`内容一致。

`run_ks50_next_v2.py`把此次修正纳入新运行入口：先完成正式开发，再执行观察式诊断。该入口已通过语法检查；本轮实际执行记录对应原控制器与恢复控制器。
