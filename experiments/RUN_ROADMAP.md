# 运行 roadmap 首轮实验

当前服务器：RTX4090 24GiB，Python3.12.11，PyTorch2.7.0+cu128。使用已有环境 `/workspace/DASP/.venv/bin/python`。

代码目录 `/workspace/DASP-roadmap-20261206` 是本轮独立快照，`data/` 和 `ckpt/` 指向原项目资源。新运行必须使用全新目录。以下命令在服务器执行：

```bash
cd /workspace/DASP-roadmap-20261206
RUN="/workspace/DASP-roadmap-20261206/logs/ks50-roadmap-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/smoke_ks50_roadmap.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/run_ks50_roadmap.py "$RUN"
```

控制器先冻结代码、输入指纹、划分和选型规则，按顺序执行诊断、九组开发评测及八项长流评测。只有通过开发与长流门槛的固定候选进入三种子确认。每个阶段使用独立进程；任何失败都会停止后续任务并写入 `status.json`。

当前运行通过后台独立进程启动，SSH 断开不会终止任务。查看 `status.json`、`controller.log` 和每个任务的日志即可定位进度；`exit-code` 为0且 `summary.json` 完整时表示该轮完成。已有完整或partial结果均不会自动覆盖；修复实现后使用新run重新冻结协议。

主要产物：

- `protocol.json`、`code/`：本轮冻结协议和代码快照。
- `smoke.json`：队列梯度/FIFO检查及真实batch的初始化、路由、梯度和重置检查。
- `diagnostics.json`：开发Top-K覆盖和首批梯度参考，不参与在线更新。
- `dev-*.json`、`stress_*.json`、条件满足时的`holdout-*.json`：逐样本与逐批记录。
- `development-selection.json`、`selection.json`：阶段选择依据及未通过原因。
- `README.md`、`results.csv`、`summary.json`：完整结果、分组和分段指标。

本轮固定矩阵见 [实现计划](ROADMAP_EXECUTION_PLAN.md)。后续修改使用独立运行目录，保留此轮作为对照。
