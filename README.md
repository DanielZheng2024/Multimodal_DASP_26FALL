# Multimodal_DASP_26FALL

DASP 多模态测试时适应复现项目。目前研究重点为 **Kinetics50 单模态受损**。

本仓库基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原作者提交历史。本次发布包括原版 Source/DASP baseline、运行与校验工具以及已完成实验的原始结果。

- [项目状态、历史尝试与下一步](PROJECT_STATE.md)
- [Baseline 环境、数据、运行命令和验证范围](docs/BASELINE.md)
- [Baseline 逐条件结果](experiments/results/baseline-B-20261201T142133Z/results.csv)
- [原作者文档与论文引用](docs/UPSTREAM_README.md)

## 已完成的 baseline

| 数据集 | Source 受损均值 % | DASP 受损均值 % | 增益（百分点） | 干净准确率 % |
|---|---:|---:|---:|---:|
| Kinetics50 | 60.96 | 67.36 | +6.39 | 82.24 |
| VGGSound | 40.97 | 47.39 | +6.42 | 63.24 |

协议：六种5级单模态损坏、每域重置、种子1；每条件分别2,466/14,046视频。干净准确率两种方法相同。以上不是论文全部损坏类型/强度的完整均值。

## 使用

按[复现说明](docs/BASELINE.md)准备环境、数据和权重后：

```bash
python experiments/baseline/run.py --datasets ks50
python experiments/baseline/run.py --datasets ks50 vggsound
```

无需GPU即可复核历史归档：

```bash
python experiments/baseline/verify_results.py
```

新可移植入口已做静态及音频处理等价检查，尚未重新执行完整GPU评测；这里发布的是历史完成结果。数据集和模型权重不纳入Git，原仓库附带的噪声/图像素材保留。

本实验分支按用户2026-12-04的追加授权，收录Token可靠性选择代码、必要评测依赖及当前/历史结果，见[实验归档说明](docs/EXPERIMENTS.md)和[项目状态](PROJECT_STATE.md)。默认baseline学习率与算法保持原设置；实验分支未合并到`main`，失败结果也完整保留。
