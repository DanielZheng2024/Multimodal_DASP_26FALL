# P5 运行与恢复

计划：[P5_PLAN_20261209.md](P5_PLAN_20261209.md)。方法：[dasp_plus.py](dasp_plus.py)。正式计分复用原审计评测器，由[evaluate_plus.py](evaluate_plus.py)只增加策略、数据范围与统一VGG AMP初始化。

本轮Run ID为`p5-unified-20261209T111558Z`，远端目录为`/workspace/DASP-roadmap-20261206/logs/p5-unified-20261209T111558Z`。执行环境`/workspace/DASP/.venv/bin/python`，工作目录`/workspace/DASP-roadmap-20261206`。

新运行须建新结果目录，复制Phase3已封存的`thresholds-ks50.json`及`thresholds-vggsound.json`，不覆盖历史目录；先分别运行：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/smoke_plus.py "$RUN" --dataset ks50
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/smoke_plus.py "$RUN" --dataset vggsound
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/run_plus.py "$RUN"
```

控制器冻结方法、评测器、基础代码、配置、权重、清单和阈值SHA；开发24项后记录软熵候选是否满足预定追加标准，再完成固定确认18项及可能的追加。每项独立进程，`.partial.json`在完成整项后才替换为正式JSON。完整结果同时要求`status.json`为complete与`exit-code`为0。

恢复时先确认旧控制器与子进程均退出，再运行同一`run_plus.py`。完整任务经方法SHA验证后跳过，所有冻结输入重新校验。中断任务的partial及日志须移入新的恢复子目录后才能整项从初始化重跑，不能拼接在线状态或直接覆盖失败文件。失败发生在正式任务时，应保留完整原因及协议修订记录。

主矩阵和本轮登记的两个补充全部完成后依次运行：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/analyze_plus.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/analyze_plus_vgg_lr.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/analyze_plus_size.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/audit_plus_completion.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/archive_plus.py "$RUN"
```

分析器复算逐条计数、配对顺序、全部干净预测、实际更新次数与双侧校准，并计算按视频聚类的配对区间。归档器保存软件环境、结束时GPU状态、生成媒体SHA，生成结果清单及tar SHA；下载后验证完整文件树、大小和SHA。数据、权重及进程句柄不进入结果归档。

预检中的确定性内核只用于关闭新增选项的新旧实现兼容性测试；正式矩阵沿用原FP16数值设置。原版自己复跑也有低位数值差异，不能把极小的单次差值解释成稳定算法增益。

## VGG音频LR补充

补充协议见[P5_VGG_LR_SUPPLEMENT.md](P5_VGG_LR_SUPPLEMENT.md)。`run_plus_vgg_lr.py "$RUN"`在VGG确认开始前登记，等待主矩阵complete后串行运行开发及条件性确认，独立输出到`vgg-a4v1/`。冻结参数为音频LR4、视觉LR1，搭配LN及无LN对照。

主矩阵和补充都结束后，先运行`analyze_plus.py "$RUN"`，再运行`analyze_plus_vgg_lr.py "$RUN"`，最后封存；归档器会拒绝在补充尚未完成或未审计时打包。全部补充结果与固定主方案的VGG开发略降、确认区间跨0的结果一同保留。

## 实际批大小阈值补充

离线`diagnose_plus_thresholds.py "$RUN"`发现VGG的20样本尾批同时决定B64/B32的旧阈值。新协议见[P5_SIZE_THRESHOLD_SUPPLEMENT.md](P5_SIZE_THRESHOLD_SUPPLEMENT.md)，仅用同大小的干净满批重新计算原公式，实际小尾批保留原阈值。

`run_plus_size.py "$RUN"`在VGG确认开始前登记，等待主矩阵和LR补充结束后，串行评测`size_lr4`与`size_plus`，最多追加一个开发入选者的确认，共最多3项。结果在`vgg-size-threshold/`。它们不与音频LR补充叠加搜索。

全部队列完成后依次运行三个分析器：`analyze_plus.py`、`analyze_plus_vgg_lr.py`、`analyze_plus_size.py`（都传入`$RUN`），再用`audit_plus_completion.py "$RUN"`独立复算晋级决策、核对登记时间、开发/确认互斥和任务完整性，最后执行`archive_plus.py "$RUN"`。归档器要求两个补充和总审计都完成。
