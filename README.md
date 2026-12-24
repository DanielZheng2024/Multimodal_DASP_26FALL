# DASP 的双侧与样本级适配

本项目复现音视频测试时适配方法 [DASP](https://arxiv.org/abs/2603.00574)，研究两个问题。音频和画面同时受损时，模型应该更新哪一侧？同一批次内只有部分片段受损时，哪些片段应该使用适配后的特征？

## 代码导读

| 入口 | 内容 |
| --- | --- |
| [模型](models/cav_mae.py) · [原始 DASP](methods/dasp.py) | CAV-MAE、模态冗余度、内外适配器与单侧更新 |
| [双侧适配](methods/ours/dual.py) | 根据路由选择单侧或双侧更新，融合源特征与适配特征 |
| [路由](methods/ours/routing.py) | 批级四状态判断、异常计数与逐片段逐模态选择 |
| [校准](methods/ours/calibration.py) | 分别校准两个编码器末四层的 LayerNorm 更新 |
| [数据](datasets/loader.py) · [损坏生成](datasets/corruptions.py) · [混合流](datasets/mixed_stream.py) | 数据划分、损坏条件与测试顺序 |
| [评估](evaluate.py) · [配置](configs/) | 实验入口、超参数与随机种子 |

## 环境与数据

使用 Python 3.12、NVIDIA GPU、支持 CUDA 12.8 的驱动和 FFmpeg。在仓库根目录运行以下命令。

```bash
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

从 [Google Drive](https://drive.google.com/drive/folders/1SWkNwTqI08xbNJgz-YU2TwWHPn5Q4z5b?usp=sharing) 或 [百度网盘](https://pan.baidu.com/s/1Xo3IxQyd_fkzMVofDWKYVw?pwd=fnha) 下载数据。按需下载 [Kinetics50 权重](https://drive.google.com/file/d/1m38uCAfwL--RP6rWtOvGee4i2SfAzbjl/view?usp=sharing) 和 [VGGSound 权重](https://www.dropbox.com/s/dl/f4wrbxv2unewss9/vgg_65.5.pth)，按下图命名。每条样本使用 WAV 音频与第 5 帧 JPG。

```text
ckpt/
├── cav-mae-ft-ks50.pth
└── cav-mae-ft-vgg.pth
data/
├── Kinetics50/
│   ├── audio_val256_k=50/
│   └── image_mulframe_val256_k=50/frame_5/
└── VGGSound/
    ├── audio_test/
    └── image_mulframe_test/frame_5/
```

已有数据可用 `--data` 指向包含音频和图像子目录的单个数据集目录，用 `--ckpt` 指定权重目录。默认按文件名和损坏条件固定随机种子，在线生成受损输入。复用预生成文件时，`baseline` 与 `main` 支持 `--prepared`，从 `<原目录>-C/<损坏类型>/severity_5/` 读取相同文件结构。

## 运行

先在 Kinetics50 上运行音频高斯噪声与画面雾化的组合。种子 1 的参考结果为 914/1,968，Top-1 为 46.44%。

```bash
python evaluate.py --dataset ks50 --method batch --condition dual_gaussian_noise_fog
```

在 VGGSound 上运行样本级适配。该条件的参考结果为 561/1,024，Top-1 为 54.79%。

```bash
python evaluate.py --dataset vggsound --protocol mixed --method sample --condition sparse_GF
```

省略 `--condition` 可运行该协议的全部条件。单方法默认使用种子 1，可用 `--seed` 修改。用 `--table` 运行表中全部方法和种子。新结果写入 `outputs/`，可用 `--output` 指定 CSV 路径。CSV 中的 `top1` 单位为百分比，混合流的 `all` 行给出整条流的准确率。

```bash
python evaluate.py --dataset ks50     --protocol baseline --table
python evaluate.py --dataset vggsound --protocol baseline --table
python evaluate.py --dataset ks50     --protocol main --table
python evaluate.py --dataset vggsound --protocol main --table
python evaluate.py --dataset vggsound --protocol mixed --table
```

## 实验与结果

每批 64 条，保留尾批。模型先预测，再用当前批次更新一次或跳过更新。切换条件时重置适配参数和优化器。类别标签用于划分与计分，损坏标记用于构造输入和分组统计。适配器只接收音视频张量。

### 原论文复现

[baseline.csv](results/baseline.csv) 记录冻结模型 `source` 和原始 `dasp` 在完整测试集上的表现。下表为六种 5 级单损的平均 Top-1（%），种子为 1。

| 数据集 | 每条件片段数 | Source | DASP |
| --- | ---: | ---: | ---: |
| Kinetics50 | 2,466 | 60.96 | 67.36 |
| VGGSound | 14,046 | 40.97 | 47.39 |

### 批级适配与消融

[main.csv](results/main.csv) 使用 [固定评估子集](datasets/splits/)（Kinetics50 每条件 1,968 条，VGGSound 每条件 1,236 条）。音频损坏包括高斯噪声、车流声、雨声，画面损坏包括高斯噪声、玻璃模糊、雾化。下表分别对六种单损、九种双损等权平均，强度均为 5。

| 方法 | KS50 单损 | KS50 双损 | VGGSound 单损 | VGGSound 双损 |
| --- | ---: | ---: | ---: | ---: |
| `dual` 双侧适配 | 67.74 | 36.43 | 45.87 | 16.23 |
| `batch` 双侧适配与校准 LN | 68.26 | 39.28 | 46.00 | 17.05 |

表中两种方法均取种子 1、2、3 的均值。`dual` 使用基础四状态规则和固定的外部适配器学习率。`batch` 还引入相对冗余度回退和分模态学习率。单独评估 LN 的作用时，对照 `no_ln` 与相同种子的 `batch`。VGGSound 另有固定学习率对照 `fixed_lr`。各方法种子见 [KS50](configs/ks50.yaml) 和 [VGGSound](configs/vggsound.yaml) 配置。

用种子 1 排列干净开发集。每侧冗余度阈值取批次最大值加 0.05 与均值加六倍总体标准差中的较大者。VGGSound 的 `batch` 及其消融对完整批单独标定，尾批沿用全开发集阈值。每侧首次更新时校准 LN 步长，使末层特征相对变化约为 3%。

### 混合批适配

[mixed.csv](results/mixed.csv) 使用 VGGSound 和种子 1。`sparse_GF` 每批包含 48 条干净和 16 条双损片段。`balanced_GF` 与 `balanced_TG` 复用相同的 1,536 条片段，每批的干净、仅音频受损、仅画面受损、双损各占 16 条，受损强度为 1 或 5。GF 组合音频高斯噪声和雾化，TG 组合车流声和画面高斯噪声。

| 混合流 | `batch` 批级 | `whole` 补充触发 | `clip` 整条片段选择 | `sample` 分模态选择 |
| --- | ---: | ---: | ---: | ---: |
| 稀疏双损 GF | 52.44 | 52.34 | 54.79 | 54.79 |
| 四状态 GF 与 TG 均值 | 47.43 | 47.30 | 48.47 | 49.25 |

每条流使用 [1,024 条干净参考](datasets/splits/references.csv)，前一半估计特征中心，后一半计算留一投影的尾部秩。以尾部概率 0.05 标记异常。音频与画面的异常片段数分别超过 11 和 9 时，额外触发双侧分支。[计数阈值](configs/mixed.yaml) 取后 512 条参考片段随机分批 32 次的最大异常数，每次用其余七批估计当前批的尾部秩。

`whole` 更新整批，`clip` 对入选片段同时开启两侧，`sample` 分别选择每条片段的音频和画面。后两者仅用入选片段计算适配损失。

## 来源

Yongbo He, Zirun Guo, Tao Jin. [Decoupling Stability and Plasticity for Multi-Modal Test-Time Adaptation](https://arxiv.org/abs/2603.00574), 2026. 原始方法、CAV-MAE 模型、数据索引、损坏实现及噪声素材来自 [he4cs/DASP](https://github.com/he4cs/DASP/tree/f43db39)。本项目的适配改进集中在 [methods/ours](methods/ours/)。
