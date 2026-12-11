# Multimodal_DASP_26FALL

DASP多模态测试时适应复现与改进。主线已合并 `exp_dual_continual` 的最终组合 **`state_plus`**：源特征四状态路由、双侧适应、后4层独立校准LayerNorm，以及VGG按批大小选阈值和双损态音频步长。

| Severity5，seeds 1/2/3均值 | 旧双侧 dual_lr4 % | 最终组合 state_plus % | 增益 pp [95%视频配对区间] |
| --- | ---: | ---: | --- |
| KS50九双损，1,968视频/条件 | 36.433 | **39.282** | +2.849 [2.433, 3.258] |
| VGGSound九双损，1,236视频/条件 | 16.226 | **17.053** | +0.827 [0.530, 1.133] |
| KS50六单损 | 67.742 | **68.259** | +0.517 [0.231, 0.799] |
| VGGSound六单损 | 45.874 | 46.000 | +0.126 [-0.310, 0.575] |

最终矩阵37项全部完成。VGG相对同阈值的 `size_plus` 双损+0.357pp，但区间跨0、单损小降0.045pp，因此保留该对照；当前最高双损均值不代表每个新增部件均已证实有效。KS50配置与P5 `plus` 相同。数据有历史暴露，协议、负收益和适用范围见[有效方案与最终结果](docs/VALIDATED_RESULTS.md)。

- [代码修改、学习率、运行命令与结果证据](docs/VALIDATED_RESULTS.md)
- [各个exp_分支与所有尝试](docs/BRANCHES.md)
- [项目状态](PROJECT_STATE.md)
- [原版Baseline复现](docs/BASELINE.md)
- [原作者说明与论文引用](docs/UPSTREAM_README.md)

## 运行

按[环境与输入说明](docs/VALIDATED_RESULTS.md#运行)准备数据、检查点和依赖后：

```bash
python experiments/run_validated.py --recipe final --dataset ks50 --dry-run
python experiments/run_validated.py --recipe final --dataset ks50 --run-dir logs/final-ks50
python experiments/run_validated.py --recipe final --dataset vggsound --run-dir logs/final-vgg
```

只复核发布结果与源码，无需GPU：

```bash
python experiments/verify_publication.py
python experiments/baseline/verify_results.py
```

## 原版复现与来源

全量六类单损、seed1、每条件重置：KS50 Source60.962% → DASP67.356%；VGGSound40.967% → 47.390%。该全量baseline与上表确认子集分别报告。

本仓库基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原作者提交历史、算法默认配置与引用。旧 `dual` / `ln` 入口和[第三轮结果](docs/PHASE3_RESULTS_20261207.md)继续保留。结果来自已完成GPU实验，归档保留原字节；本次合并只进行CPU离线验证，新公共入口未整套GPU重跑。roadmap原文及快照保留本地并加入gitignore，数据与模型权重另行准备。

主线只跟踪运行代码、汇总结果、协议和阈值。逐样本预测、日志、重复源码快照及历史研究脚本保存在[固定归档提交](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a)。原始归档继续留在本地并被忽略；当前离线检查复核汇总计数和运行接口，不声称重新计算了逐样本预测。目录用途、完整证据获取方式及12M行来源见[仓库整理说明](docs/REPOSITORY_LAYOUT.md)。
