# Multimodal_DASP_26FALL

DASP多模态测试时适应复现与改进。主线收录 **双模态受损的双侧适应（LR×4）** 和 **KS50单损的校准LayerNorm（音频LR1、视觉LR4）**。

| 有效方案与评测范围 | 原版DASP % | Plastic LR×4 % | 发布方案 % |
| --- | ---: | ---: | ---: |
| 双侧，KS50六个非对角双损，1,968视频/条件 | 32.021 | 33.122 | **36.137** |
| 双侧，VGGSound九组双损，1,236视频/条件 | 13.619 | 14.824 | **16.217** |
| 校准LN，KS50六单损，1,968视频/条件、三种子平均 | 67.197 | 67.748 | **68.264** |

LN相同模态学习率的无LN对照为67.847%，LN额外增益+0.418pp。VGG LN整体增益区间跨0；KS50三组双损开发原晋级门槛未通过，六组补充与VGG固定确认取得上述增益。协议、区间、负收益条件和适用范围见[有效方案与最终结果](docs/VALIDATED_RESULTS.md)。

- [代码修改、学习率、运行命令与结果证据](docs/VALIDATED_RESULTS.md)
- [各个exp_分支与所有尝试](docs/BRANCHES.md)
- [项目状态](PROJECT_STATE.md)
- [原版Baseline复现](docs/BASELINE.md)
- [原作者说明与论文引用](docs/UPSTREAM_README.md)

## 运行

按[环境与输入说明](docs/VALIDATED_RESULTS.md#运行)准备数据、检查点和依赖后：

```bash
python experiments/run_validated.py --recipe dual --dataset ks50 --dry-run
python experiments/run_validated.py --recipe dual --dataset ks50 --run-dir logs/validated-dual-ks50
python experiments/run_validated.py --recipe ln --dataset ks50 --run-dir logs/validated-ln-ks50
```

只复核发布结果与源码，无需GPU：

```bash
python experiments/verify_publication.py
python experiments/baseline/verify_results.py
```

## 原版复现与来源

全量六类单损、seed1、每条件重置：KS50 Source60.962% → DASP67.356%；VGGSound40.967% → 47.390%。该全量baseline与上表确认子集分别报告。

本仓库基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原作者提交历史、算法默认配置与引用。结果为已完成GPU实验，发布文件保留原字节；新公共调度入口做了离线检查。数据与模型权重按原作者说明另行准备。
