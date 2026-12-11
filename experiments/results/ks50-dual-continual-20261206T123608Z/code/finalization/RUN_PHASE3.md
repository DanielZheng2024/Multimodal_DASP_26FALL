# 第三轮运行入口

固定矩阵见[PHASE3_PLAN.md](PHASE3_PLAN.md)。服务器环境为`/workspace/DASP/.venv/bin/python`，代码目录`/workspace/DASP-roadmap-20261206`；数据与权重复用原项目。新增图像缓存在`cache/phase3-media/`，缺失音频损坏在内存生成。玻璃模糊依赖`/workspace/DASP/prep/fast_glass.py`及其C内核，输入指纹随协议保存。

使用新结果目录，依次执行：

```bash
cd /workspace/DASP-roadmap-20261206
RUN="/workspace/DASP-roadmap-20261206/logs/ks50-dual-continual-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN/code"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/calibrate_phase3.py "$RUN" --validate
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/smoke_phase3.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/run_phase3.py "$RUN"
```

控制器依次运行双损开发与条件满足时的三种子确认、21域正/倒序continual、单模态收官、固定VGGSound迁移。每项评测独立进程，完整预测、实际更新和重置事件保存在JSON。`status.json`的`state=complete`、`exit-code=0`及完整`summary.json`共同表示主流程结束。

本轮三组双损开发没有候选过线，因此另登记固定`dual_lr4`与四组对照的六个非对角组合诊断，补齐九组双损覆盖。该补充不改变主流程晋级规则与VGGSound固定方案：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/run_dual_pair_audit.py "$RUN"
```

补充入口先保存自己的协议，若主流程仍在运行则等待其完成，再串行使用GPU。结果位于`pair-audit/`，该目录有独立`status.json`、`summary.json`和`README.md`。本轮主流程与补充均结束后执行：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/audit_phase3.py "$RUN"
```

该审计复核冻结源文件、阈值、分割、历史对照、观察器对照、校准及重置记录，并保存新增图像的SHA清单。媒体留在服务器，结果归档下载日志、预测、代码、协议与清单。实现和数据默认设置保持分离，已有完整或partial结果不会自动覆盖。

2026-12-07服务器重启后，本轮已有16项完整结果，倒序continual的原版DASP在中途停止。确认原控制器和评测进程均已退出后，使用恢复入口：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/resume_phase3.py "$RUN"
```

恢复入口首先核对原协议中的代码、权重、素材与阈值指纹，复用已完成结果，将中断任务的partial和日志移入独立`recovery/<UTC>/`后整项重跑。冻结控制器的选型与评测代码逐字保留，只替换初始化和任务派发；生成的控制器及差异文件随恢复记录保存。主流程结束后接着恢复已登记的`pair-audit/`，两者串行使用GPU。已有选型记录与完整结果通过SHA复核，保持原字节。

倒序观察器对照出现2/10,458条预测变化、净少答对1条后，另登记两项原配置复跑，分别重复LR×4和只观察不重置的倒序流。该检查在主流程及双损补充结束后串行执行，输出于`numeric-repeat/`，不改变原选型：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python -u experiments/run_phase3_numeric_repeat.py "$RUN"
```

全部评测结束后，再运行`analyze_phase3.py "$RUN"`及`audit_phase3.py "$RUN"`。附加分析保存continual相对LR×4/固定周期的配对视频区间、KL开关预测比较与跨任务路由混淆；区间条件于已观察的适应轨迹，重采样时不重新训练。

LN模态解耦方案通过双顺序长流后，增加相同末端学习率、去掉LN的匹配对照。协议在查看留出分数前固定；条件为主流程原门槛选中该方案，否则跳过。入口`run_phase3_modality_control.py "$RUN"`等待前述运行结束，依次评测开发、正/倒序长流及三种子确认，保存于`modality-control/`。包装器仅在其独立进程内新增策略字典，沿用冻结方法和评测器；原默认配置、主矩阵和选型不变。

依roadmap的跨任务LN验证，在看到KS50第一个确认种子后，固定条件性VGGSound迁移：若原门槛晋级且三种子平均超过LR×4，则在1,236个确认视频的六单损+干净上评测同一LN组合及相同模态LR、不含LN的对照。入口`run_phase3_vgg_ln.py "$RUN"`等待所有前序流程结束，输出`vgg-ln-transfer/`；复用主流程相同视频、每条件重置的VGGSound参考行，不根据VGG成绩调整参数。

### VGGSound混合精度恢复

VGGSound原版对照在首个音频高斯batch出现`external_adapter_a.weight`梯度Inf，默认GradScaler从65536降至32768并跳过更新，触发严格步数检查。`smoke_phase3_vgg_amp.py`复现该事件；统一初始缩放4096后，8配置×3条件×2批的实际更新均符合路由计划、梯度有限、首次预测与Source一致。初版诊断把所有受损批都要求为一步，遇到四状态合法旁路后修正为比较路由计划步数，原诊断也已保留。

数值修订保存在`vgg-numerics-protocol.json`。所有VGGSound适应方法（含PTA、连续流、LN及其匹配对照）统一初始scale4096，仍用原FP16 autocast、动态缩放参数、学习率和损失。原方法、评测器与主协议文件保持原字节；`phase3_amp_entry.py`包装入口在每份VGG结果中记录实际数值策略及其SHA。纯前向Source和干净阈值直接复用，KS50设置保持原值。

已结束原进程、完成数值smoke后，通过`resume_phase3_numerics.py "$RUN"`恢复本次已登记的全部控制器。它归档失败任务、复用已完成结果，并按主流程→双损补充→数值复跑→匹配LR对照→VGG LN迁移串行执行；原控制器决策代码和补充协议保持冻结，实际包装命令记入任务argv。该入口针对本次中断状态，已有修订协议时会拒绝重复初始化。

### 最终审计与归档

主流程和四个补充目录均为`complete`、退出码为0且恢复控制器已退出后，按顺序执行：

```bash
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/analyze_phase3.py "$RUN"
OMP_NUM_THREADS=4 /workspace/DASP/.venv/bin/python experiments/audit_phase3.py "$RUN"
/workspace/DASP/.venv/bin/python experiments/archive_phase3.py "$RUN"
```

归档器复核审计脚本指纹，保存冻结源文件、恢复/分析代码、玻璃模糊辅助源码与二进制、软件版本和结束时GPU状态，随后生成逐文件SHA清单和tar包。数据媒体、权重与已有噪声素材保留在服务器，其指纹随结果记录。压缩后再次逐文件校验，发现仍有写入会中止；已有清单时拒绝重新封存。

下载后应先核对独立传输记录中的tar SHA和清单SHA，再核对归档成员安全性、完整文件树、每个文件的大小及SHA。先前已同步的完成文件必须与最终归档一致。下载校验记录和最终中文结论放在封存目录之外，封存目录不再修改。

本地验证入口为`verify_phase3_archive.py <tar路径> --sha256 <远端返回的tar哈希> --manifest-sha256 <远端返回的清单哈希>`；tar与其`.tar.gz.json`传输记录放在同一目录。验证器保留已有完整文件，只写入缺少的文件，并比较本地源代码与冻结/补充快照；版本库原文件仅允许LF/CRLF差异，新增实验代码要求逐字节一致。成功后生成独立的`<run ID>-local-verification.json`。
