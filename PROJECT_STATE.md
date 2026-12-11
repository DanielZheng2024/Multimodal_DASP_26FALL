# Project State — Multimodal_DASP_26FALL

更新：2026-12-11（Asia/Shanghai）。用户授权推送相关代码，并将最强实验分支及最终方法合并到main。来源为已推送的 `exp_dual_continual`（`3dc72adb2991b04f91f0a60f9a093457588b15c5`）；roadmap原文及快照继续留在本地并由gitignore排除。

## 主线最终方法

- 公共入口：`python experiments/run_validated.py --recipe final --dataset ks50|vggsound`。默认severity5、seeds1/2/3；支持已登记的severity3/4（默认seed1），复用冻结实现和输入指纹。
- `state_plus`：源特征四状态路由与相对冗余回退；双损同时更新两侧external与后4层LN，各侧LN首步特征位移独立校准3%；双损冻结internal、关闭KL。
- KS50 external音频/视觉1e-4/4e-4，与P5 plus相同。VGG仅both态4e-4/1e-4，其他状态1e-4/1e-4；B64使用满批干净标定阈值，20样本尾批使用原阈值。
- 主线保留旧dual/LN入口、原版DASP默认参数及上游历史。VGG同时暴露 `size_plus` 和 `state_no_ln` 匹配对照，完整探索记录随分支合并保留。

## 最终结果与限制

37/37项已完成：592条件、848,832计分实例。severity5三种子九双损，KS50 **39.282%**（旧双侧36.433%，+2.849pp，95%视频配对区间[2.433,3.258]）；VGG **17.053%**（16.226%，+0.827pp，[0.530,1.133]）。六单损分别68.259%与46.000%。severity3/4各seed1的双损均有提升。

当前组合拥有本轮最高双损确认均值。VGG相对size_plus额外+0.357pp的区间[-0.012,0.731]跨0，单损小降0.045pp；状态切换也没有相对固定音频LR4的确认比较。KS50配置未增加新的状态LR贡献。确认视频与强度扩展有历史暴露，区间条件于观察到的适应流。mixed_domains和B8/16尚未执行。

详细数值、负收益与代码说明见[当前主线结果](docs/VALIDATED_RESULTS.md)、[最终报告](experiments/STATE_FINDINGS_20261210.md)、[P5报告](experiments/P5_FINDINGS_20261209.md)。旧主线第三轮结果见[历史报告](docs/PHASE3_RESULTS_20261207.md)。

## 合并与证据

本次只在本地CPU检查代码、结果和新公共入口，没有新的GPU实验。算法与冻结源码保持一致；公开final矩阵对应原31项确认/扩展，不重复开发筛选。验证脚本核对P5/状态步长发布文件SHA、37项原始预测/计数、冻结运行源码、命令矩阵、调度适配器及输出目录保护。新入口未整套GPU重跑，外部媒体缓存未重新哈希。

主线原第三轮发布清单和校验记录保留原名；实验分支同名清单另存为 `docs/publication-20261207-experiments.json` 和 `docs/publication-validation-20261207-experiments.json`。P5与状态步长清单保持原字节。最新离线检查见[publication-validation-20261211.json](docs/publication-validation-20261211.json)。

后续若继续实验，使用新目录及独立协议；优先新的确认数据。唯一发布目标为 `project`（DanielZheng2024/Multimodal_DASP_26FALL），保留 `he4cs/DASP` 归属。原始用户工作区和未跟踪文件未改动。
