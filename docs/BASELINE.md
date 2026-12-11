# Baseline 复现与结果

此仓库基于 [he4cs/DASP](https://github.com/he4cs/DASP) 的 `f43db39`，保留原始算法及默认学习率。论文和引用见[原作者说明](UPSTREAM_README.md)。项目状态与各实验分支的尝试见[PROJECT_STATE.md](../PROJECT_STATE.md)。

## 已完成结果

历史实验目录：[baseline-B-20261201T142133Z](../experiments/results/baseline-B-20261201T142133Z/)。Source不做适应，DASP使用原默认超参数。每项全量、种子1，六种5级单模态损坏等权平均。

2026-12-11主线整理后仅保留baseline汇总、清单、环境和来源信息，日志与源码副本留在固定归档提交和本地。`pid` 同样不再跟踪。原始哈希清单及结果字节不变；[当前文件范围](repository-layout.json)和[历史句柄省略记录](baseline-publication-omissions.json)解释差异，离线验证器仅复核保留证据及汇总准确率，支持精简后的全新克隆。

| 条件 | Kinetics50 Source % | Kinetics50 DASP % | VGGSound Source % | VGGSound DASP % |
|---|---:|---:|---:|---:|
| 干净 | 82.24 | 82.24 | 63.24 | 63.24 |
| 画面高斯 | 48.66 | 53.45 | 52.95 | 54.49 |
| 画面玻璃模糊 | 60.79 | 68.57 | 57.21 | 57.83 |
| 画面雾化 | 46.59 | 63.91 | 55.43 | 57.32 |
| 音频高斯 | 74.33 | 75.02 | 37.20 | 42.65 |
| 音频车流 | 65.17 | 71.09 | 21.22 | 36.88 |
| 音频雨声 | 70.24 | 72.10 | 21.79 | 35.17 |
| 六种受损均值 | 60.96 | 67.36 | 40.97 | 47.39 |

Kinetics50每条件2,466视频，VGGSound每条件14,046视频。精确计数见[results.csv](../experiments/results/baseline-B-20261201T142133Z/results.csv)，未舍入的均值见[summary.json](../experiments/results/baseline-B-20261201T142133Z/summary.json)。这是指定六种损坏的复现子集，不能直接当作论文所有类型/强度的平均成绩。

## 环境与输入

历史环境为Linux、Python3.12.11、RTX4090 24GiB、PyTorch2.7.0+cu128。完整记录见[environment.txt](../experiments/results/baseline-B-20261201T142133Z/environment.txt)。下面安装项按该环境整理；系统还需FFmpeg与libsndfile（图像损坏生成时可能需要ImageMagick）。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-baseline.txt
```

原仓库的`requirements.txt`保留为来源记录；本次历史运行实际使用的是上面的匹配PyTorch三件套与归档环境。本发布未在新环境重新执行整套安装/GPU推理。

数据与权重按[原作者准备说明](UPSTREAM_README.md#2-preparation)取得，放入以下位置：

```text
ckpt/cav-mae-ft-ks50.pth
ckpt/cav-mae-ft-vgg.pth
data/Kinetics50/audio_val256_k=50/
data/Kinetics50/image_mulframe_val256_k=50/
data/Kinetics50/audio_val256_k=50-C/<corruption>/severity_5/
data/Kinetics50/image_mulframe_val256_k=50-C/<corruption>/severity_5/frame_5/
data/VGGSound/audio_test/
data/VGGSound/image_mulframe_test/
data/VGGSound/audio_test-C/<corruption>/severity_5/
data/VGGSound/image_mulframe_test-C/<corruption>/severity_5/frame_5/
```

所需图像损坏为`gaussian_noise`、`glass_blur`、`fog`；音频为`gaussian_noise`、`traffic`、`rain`。图像使用原评测的中间帧`frame_5`；数据生成代码见`preprocess/`。数据文件名/类别以`datasets/*_list/`为准。为了可比，请沿用同一批已生成受损数据；原生成脚本的随机损坏重采样不保证逐样本一致。

历史检查点SHA-256：

| 文件 | SHA-256 |
|---|---|
| `cav-mae-ft-ks50.pth` | `d850fcc147bbecd9c01b612b54021481b1007ce8cfe4975424cf292683138789` |
| `cav-mae-ft-vgg.pth` | `39ae5324aa39c6e87868a914424706505c611d899a124235a2eaf4bde3804527` |

VGGSound的`traffic`/`rain`文件若未落盘，发布运行器会用已有干净WAV和官方噪声素材，调用原`apply_external_noise`在内存生成WAV，再走原频谱流程。若文件存在则直接读取，不重复加噪。其他缺失媒体会报错，不允许以占位输入继续评测。

## 运行与校验

从仓库根目录执行：

```bash
# 不启动GPU，只查看将运行的命令。
python experiments/baseline/run.py --datasets ks50 vggsound --dry-run

# 仅Kinetics50，或两个数据集。
python experiments/baseline/run.py --datasets ks50
python experiments/baseline/run.py --datasets ks50 vggsound

# 自选新的输出目录；已有目录会被拒绝，避免覆盖。
python experiments/baseline/run.py --output logs/my-baseline

# 不需要数据集、权重或GPU：复核已发布历史结果。
python experiments/baseline/verify_results.py

# 需要音频预处理依赖，不需要GPU：检查内存WAV与官方落盘WAV一致。
python experiments/baseline/check_audio_overlay.py
```

默认生成新的`logs/baseline-<UTC>/`，包括命令、环境、输入哈希、逐项结果、日志及状态。协议固定`reset_each_shift`、batch64、workers4、seed1、AMP，默认学习率仍`1e-4`。历史运行在4090上共28.13分钟，峰值PyTorch allocated 3.51GiB；新机器耗时可能不同。

## 已验证内容与限制

- 39个历史文件SHA、28个条件的计数/准确率/CSV/均值、19个当前源文件及5份噪声素材均核对通过。归档与噪声要求逐字节SHA一致；源文件只允许Git造成的LF/CRLF换行规范化。
- 原方法仅有历史就存在的可选观察回调，baseline设为`None`；网络、损失和超参数没有本次算法修改。
- 新入口和历史入口的任务协议一致，但组织路径已可移植化。历史未归档的`prep/run_dual.py`用官方函数包装替代，8个合成案例覆盖两种噪声、长短音频、severity1/5及采样率/声道不同的输入，WAV逐字节相等。
- **新入口尚未重跑完整GPU评测**。音频WAV等价和静态检查不能替代端到端推理验证；表中结果来自历史完成记录。
- 原始结果目录内脚本和绝对路径保留作历史证据，不是新的执行入口。原始README中的本机链接不适用于GitHub，应使用本页链接。
- CUDA默认设置允许少量数值波动，单种子结果不等同于多种子显著性结论。

以后维护结果时追加新run ID，保留历史归档，更新`PROJECT_STATE.md`。
