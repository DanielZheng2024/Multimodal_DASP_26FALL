# 有效方案、代码修改与最终结果

> 2026-12-11主线已精简。下文记录实验完成时的完整归档状态；当前只保留汇总证据，原始预测、历史脚本及完整核验见[固定归档提交](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a)。

2026-12-07 发布。`main` 收录双模态受损的固定双侧适应与 KS50 单损的校准 LN；完整探索见[分支索引](BRANCHES.md)。原始实验为 `ks50-dual-continual-20261206T123608Z`，在发布前完成，全部第三轮共69项、860条件、822,216条计分实例。

## 最终结果

准确率单位为%，增益为百分点（pp）。各行使用相同输入、流顺序与数值策略的对照。

| 方法与场景 | 原版DASP | Plastic LR×4 | 发布方案 | 相对LR×4及95%视频配对区间 |
| --- | ---: | ---: | ---: | --- |
| 双侧适应，KS50六个非对角双损，1,968视频/条件、seed1 | 32.021 | 33.122 | **36.137** | **+3.015** [2.278, 3.777] |
| 双侧适应，VGGSound九组双损，1,236视频/条件、seed1 | 13.619 | 14.824 | **16.217** | **+1.393** [0.926, 1.861] |
| 校准LN，KS50六单损，1,968视频/条件、三种子均值 | 67.197 | 67.748 | **68.264** | **+0.517** [0.243, 0.796] |

LN的相同模态学习率、无LN对照为 **67.847%**；LN额外增益 **+0.418pp [0.209, 0.621]**，三个种子分别 +0.381/+0.508/+0.364pp。这一区分了模态学习率分配与LN更新的收益。

双侧方案的KS50六单损正确性与LR×4相同，VGG六单损均值相同；干净预测与对应Source逐条一致。KS50双损收益主要来自带雾化组合，两种雨声组合仍下降。三组对角开发中双侧33.333%、LR×4 33.534%，原+1pp晋级门槛未通过；六组非对角补充按另行登记的固定方案执行。开发和补充使用不同视频规模，分别报告。

VGGSound的LN迁移为45.847%，相同模态LR对照45.725%，差值+0.121pp [-0.229, 0.458]；整体优势未确认。主线推荐范围为KS50单损。KS50既有留出在前期探索中已使用；VGG为每类4个开发与4个互斥确认视频，两组各1,236。区间按视频聚类，条件于已观察的在线适应轨迹。

## 代码与配置

| 配置 | 实现和修改 | 实际学习率 |
| --- | --- | --- |
| `dual_lr4` | [Phase3DASP](../experiments/dasp_phase3.py)：干净校准阈值识别clean/audio/video/both；双损同时更新两侧可塑末端，冻结稳定分支、关闭双损KL；单损保留相应单侧机制 | external音频/视觉4e-4，internal 1e-4 |
| `ln4_p3_modality_lr` | [NextDASP](../experiments/dasp_next.py)及[RoadmapDASP](../experiments/dasp_roadmap.py)：更新路由受损侧后4层LN，按首次无标签特征位移3%校准步幅；冻结Source参照和前部特征 | external音频1e-4、视觉4e-4；internal 1e-4；LN基于1e-4按模态校准 |
| `plastic_lr4` | 同一评测路径中的强对照，仅可塑末端LR×4 | external 4e-4，internal 1e-4 |
| `plastic_modality_lr` | 相同音频/视觉末端LR、无LN更新，隔离LN增益 | external音频1e-4、视觉4e-4；internal 1e-4 |

三个继承模块、数据模块、评测器及数值包装器均沿用实际GPU运行源码，发布仅规范化活动文本文件的LF换行。共享模块保留内部消融分支，公共入口只暴露上表有效方案及Source/DASP/PTA等必要对照。完整扫描控制器、恢复逻辑和其他尝试位于 `exp_` 分支。`ks50_single.py`、`ks50_adaptation.py`作为原数据划分、媒体检查和写入工具的依赖一并保留。

原版 `methods/dasp.py` 和 `cfgs/*/dasp.yaml` 的默认算法与LR保持原设置。VGG适应方法统一使用原FP16 autocast、GradScaler初始scale4096；原65536溢出及修订证据保存在归档，KS50维持原值。评测严格检查先预测后更新、有限输出、实际更新次数与计划一致、按条件重置和干净旁路。

## 运行

按[Baseline说明](BASELINE.md#环境与输入)准备Linux、Python3.12、PyTorch2.7.0+cu128及匹配torchvision/torchaudio、数据和权重。完整测量环境见[final-environment.json](../experiments/results/ks50-dual-continual-20261206T123608Z/final-environment.json)。使用相同数据清单、权重与受损媒体；现有损坏直接复用，缺失损坏通过冻结数据模块生成，新增图像在 `cache/phase3-media`。

玻璃模糊的历史C内核以源码发布，在Linux本机编译：

```bash
gcc -O3 -shared -fPIC experiments/support/glass_kernel.c -o experiments/support/glass_kernel.so
```

从仓库根目录运行：

```bash
# 查看固定矩阵，无需PyTorch、数据或GPU，不创建输出目录。
python experiments/run_validated.py --recipe dual --dataset ks50 --dry-run
python experiments/run_validated.py --recipe ln --dataset ks50 --dry-run

# 每项独立进程；每个目录必须全新。双损默认seed1，KS50 LN默认seeds1/2/3。
python experiments/run_validated.py --recipe dual --dataset ks50 --run-dir logs/validated-dual-ks50
python experiments/run_validated.py --recipe dual --dataset vggsound --run-dir logs/validated-dual-vgg
python experiments/run_validated.py --recipe ln --dataset ks50 --run-dir logs/validated-ln-ks50

# 固定LN跨任务核对（历史结果整体区间跨0）。
python experiments/run_validated.py --recipe ln --dataset vggsound --run-dir logs/validated-ln-vgg
```

公共入口复用冻结阈值和划分，核对运行源码、数据清单、噪声素材和检查点指纹，记录本次命令、结果和代码SHA。支持 `--seeds` 指定新的流顺序；报告另行标明种子。结果中 `complete=true`，目录 `status.json` 为 `complete` 表示完整结束；失败保留日志及partial，新评测另用新目录。

## 结果与发布校验

- [逐条件汇总](../experiments/results/ks50-dual-continual-20261206T123608Z/results.csv)、[完整附加统计](../experiments/results/ks50-dual-continual-20261206T123608Z/additional-analysis.json)、[最终审计](../experiments/results/ks50-dual-continual-20261206T123608Z/final-audit.json)。
- [KS50双损原始预测](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a/experiments/results/ks50-dual-continual-20261206T123608Z/pair-audit)、[匹配LR对照](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a/experiments/results/ks50-dual-continual-20261206T123608Z/modality-control)、[VGG LN迁移](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a/experiments/results/ks50-dual-continual-20261206T123608Z/vgg-ln-transfer)。
- [完整第三轮报告与所有尝试](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/blob/exp_dual_continual/experiments/PHASE3_FINDINGS_20261207.md)。
- [发布文件SHA及省略清单](publication-20261207.json)、[活动运行源码指纹](validated-runtime.json)、[发布检查记录](publication-validation-20261207.json)。

主线归档为有清单的原始文件子集，保留所选结果、必要对照、协议与审计。原始归档manifest保持原字节，完整剩余文件位于 `exp_dual_continual`；省略项按发布清单解释。最终审计覆盖全部69项，10,769次实际更新与计划一致，46次LN校准、156次重置已核对。

发布检查包括历史文件SHA、源码与冻结快照一致性、逐样本计数/均值和四组命令矩阵。测量所用模型、损失和评测器已有完整GPU执行记录；新公共调度入口在此次发布做了离线检查，尚未从该入口整套GPU重跑。
