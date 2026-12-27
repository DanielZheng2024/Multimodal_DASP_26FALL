# Multimodal Test-Time Adaptation with DASP

本项目聚焦 DASP 的复现与改进。我们在 Kinetics50-C 和 VGGSound-C 上复现了 [DASP](https://arxiv.org/abs/2603.00574) 的单模态受损实验，并探索了 Dual Adaptation、LayerNorm Calibration 和 Sample-level Adaptation，以处理音频和画面同时受损、同一 batch 内各样本受损情况不同的场景。

## 1. Repository Structure

```text
├── evaluate.py                # 统一评估入口
├── requirements.txt
├── configs/                   # 实验配置与超参数
├── models/
│   └── cav_mae.py             # CAV-MAE backbone
├── methods/
│   ├── dasp.py                # Original DASP
│   └── ours/
│       ├── dual.py            # Dual Adaptation
│       ├── calibration.py     # LayerNorm Calibration
│       └── routing.py         # Batch-level & Sample-level Routing
├── datasets/
│   ├── loader.py              # 数据加载
│   ├── corruptions.py         # 音视频损坏生成
│   ├── mixed_stream.py        # Mixed-batch 构造
│   ├── splits/                # 数据集划分
│   └── assets/                # 音频噪声素材
└── results/                   # 实验结果
```

## 2. Getting Started

### Environment

使用 Python 3.12、PyTorch 2.7.0、CUDA 12.8 和 FFmpeg。在仓库根目录运行以下命令。

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Datasets & Checkpoints

| Resource | Download |
| --- | --- |
| Kinetics50 & VGGSound | [Google Drive](https://drive.google.com/drive/folders/1SWkNwTqI08xbNJgz-YU2TwWHPn5Q4z5b?usp=sharing) / [百度网盘](https://pan.baidu.com/s/1Xo3IxQyd_fkzMVofDWKYVw?pwd=fnha) |
| Kinetics50 Checkpoint | [Google Drive](https://drive.google.com/file/d/1m38uCAfwL--RP6rWtOvGee4i2SfAzbjl/view?usp=sharing) |
| VGGSound Checkpoint | [Dropbox](https://www.dropbox.com/s/dl/f4wrbxv2unewss9/vgg_65.5.pth) |

下载后按以下结构命名和放置文件。评估时默认在线生成受损样本。

```text
├── ckpt/
│   ├── cav-mae-ft-ks50.pth
│   └── cav-mae-ft-vgg.pth
└── data/
    ├── Kinetics50/
    │   ├── audio_val256_k=50/
    │   └── image_mulframe_val256_k=50/frame_5/
    └── VGGSound/
        ├── audio_test/
        └── image_mulframe_test/frame_5/
```

## 3. Evaluation

### Quick Start

```bash
# Original DASP
python evaluate.py --dataset ks50 --protocol baseline --method dasp

# Dual Adaptation + LayerNorm Calibration
python evaluate.py --dataset ks50 --method batch

# Sample-level Adaptation
python evaluate.py --dataset vggsound --protocol mixed --method sample
```

### Experiments

| Protocol | Methods | 实验内容 |
| --- | --- | --- |
| `baseline` | `source`, `dasp` | 原论文复现 |
| `main` | `source`, `dasp`, `dual`, `no_ln`, `fixed_lr`, `batch` | 单损、双损及消融实验 |
| `mixed` | `batch`, `whole`, `clip`, `sample` | Mixed-batch 实验 |

`fixed_lr` 和 `mixed` 仅适用于 VGGSound。使用 `--table` 运行对应 protocol 下的全部方法和随机种子。

```bash
python evaluate.py --dataset ks50     --protocol baseline --table
python evaluate.py --dataset vggsound --protocol baseline --table

python evaluate.py --dataset ks50     --protocol main --table
python evaluate.py --dataset vggsound --protocol main --table

python evaluate.py --dataset vggsound --protocol mixed --table
```

结果默认保存至 `outputs/`。更多参数见 `python evaluate.py --help`。

VGGSound 混合批次补充实验见[复现与消融结果](results/mixed_supplement/README.md)和[运行与校验步骤](experiments/mixed/README.md)，包含三种输入顺序、Source 和 DASP 对照、Oracle 掩码与检测阈值消融。

## Acknowledgements

本项目基于 [he4cs/DASP](https://github.com/he4cs/DASP/tree/f43db39) 实现。

> He, Y., Guo, Z., & Jin, T. (2026). [Decoupling Stability and Plasticity for Multi-Modal Test-Time Adaptation](https://arxiv.org/abs/2603.00574). CVPR.
