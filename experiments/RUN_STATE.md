# 状态感知步长运行与归档

固定协议见[STATE_PLAN_20261210.md](STATE_PLAN_20261210.md)，方法见[dasp_state.py](dasp_state.py)。本轮目录为`logs/state-step-20261209T165551Z`，工作目录`/workspace/DASP-roadmap-20261206`，Python为`/workspace/DASP/.venv/bin/python`。

在新目录中准备已封存的`thresholds-ks50.json`、`thresholds-vggsound.json`与本地`input-roadmap.md`。阈值来自Phase3/P5原标定，不能按本轮评分重新调整。原roadmap仅用于本地溯源，不进入Git。若有已知关机时间，另写`deadline.json`，包含带时区的`estimated_shutdown_utc`；控制器在剩余不足25分钟时不再启动新评测。

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/run_state.py "$RUN"
```

控制器先冻结输入SHA和协议，执行两个数据集的真实batch检查，再运行六项VGG开发对照。唯一候选`state_plus`过全部固定门槛后才追加31项确认/扩展；否则以六项完成。禁止根据确认分数改参数或追加新候选。正式结果需要`status.json`为complete和`exit-code`为0，同时由分析器核对实际任务集合。

预检包含源LN不变、更新前计分、两侧梯度、双损无KL、干净零更新、独立3%校准、reset，以及真实连续状态切换中的学习率恢复和Adam状态保留。确定性内核只用于新旧实现兼容性；正式评测使用原FP16，VGG初始scale4096、KS50为65536。

恢复前确认旧控制器和子进程均已退出。完整结果只能在冻结输入不变时跳过。若中断发生在一项评测内，保留日志、partial预测和失败状态，另记恢复说明后整项从初始模型重跑；不能拼接在线轨迹。预检失败若需修改源码，应保留失败目录并新建运行，不能覆盖已冻结的源文件与协议。

控制器结束、GPU空闲后依次执行：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/analyze_state.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/archive_state.py "$RUN"
```

若重启为无GPU模式，分析器只在CPU上读取现有预测和复算统计；可设置`CUDA_VISIBLE_DEVICES=`。归档器使用`archive_state.py "$RUN" --cpu-only`，只检查已有评测/控制器进程并读取文件，不查询GPU。环境记录明确标记为运行后CPU归档状态，不将其当作实验时GPU状态；不启动模型评测。

用户只要求汇总代码和现有结果时，可再加`--results-only`，跳过外部图像缓存的重新读取；清单会明确`media_cache_reverified=false`、媒体审计未执行，不能声称缓存图片逐张复核通过。结果、代码文件本身仍逐一按大小和SHA封存。归档器仅依赖Python标准库，不导入模型框架。2026-12-10的无GPU收尾采用此模式；先前耗时较长的媒体读取尝试及原因保存于`archival-attempt1/`，未影响正式评测。

只有固定关机预留触发的正常操作性停止，可向分析器加`--allow-operational-stop`；输出必须明确`matrix_complete=false`和未完成任务，不能将部分矩阵当作全部完成。其他失败需要单独修复或披露。

分析器复算开发晋级、所有实例/批次/更新计数、源特征路由、实际external学习率、批大小阈值、梯度和校准，并核对同轮输入与干净预测。多种子区间将同一视频全部种子和条件一起聚类，bootstrap5000次；它条件于已观察适应流，不重新适应，未作多重比较校正。severity3/4各自报告，历史上做过路由诊断，不称全新盲测。

归档器校验P5以来已有缓存图像的大小和SHA，记录新增媒体、环境及结束时GPU状态，然后封存文件清单和压缩包SHA。下载后必须再次核对完整文件树、大小和SHA。本地压缩包包含roadmap原文，不能推送；Git发布清单单独记录roadmap和运行句柄等省略项，保留原始归档清单字节。
