# VGGSound 混合批次补充实验

[查看结果和分步消融](../../results/mixed_supplement/README.md) · [原始混合批次表](../../results/mixed.csv) · [核心路由实现](../../methods/ours/routing.py)

## 复核已发布的汇总表

在仓库根目录使用 Python 3.12 和 NumPy，无需权重、数据或 GPU。

```bash
python -B experiments/mixed/verify.py
```

脚本检查实验组合、分组计数、原版复现、带日志重跑、各顺序的配对差和阈值表，并用 312 条分组记录重建均值与标准差。仓库只保留汇总数据。重新计算视频级区间、核验每个片段的预测和掩码需要下方的逐条运行记录。

## 在 GPU 上重跑

使用包含 [f5a68dc](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/commit/f5a68dc49051739b086d75c40494ce2d2daa74d2) 提交的 Git 克隆。准备脚本使用本地 Git 对象导出当时的 30 个文件，恢复实验时的文本换行，并核验整套快照的 SHA-256。它在独立的 `outputs/mixed_supplement/` 下工作。脚本通过目录符号链接读取权重和数据。原来的 `results/mixed.csv` 保持不变。

1. 按[项目环境和数据说明](../../README.md#2-getting-started)配置 Linux、Python 3.12、CUDA、FFmpeg 和依赖。原运行使用 RTX 3080 Ti 12 GB、PyTorch 2.7.0+cu128、torchvision 0.22.0、torchaudio 2.7.0、timm 1.0.25。预期权重为 `ckpt/cav-mae-ft-vgg.pth`，数据根目录为 `data/VGGSound`，含 `audio_test/` 与 `image_mulframe_test/frame_5/`。
2. 若已解压数据，直接进入下一步。若仅有 [VGGSound 基准归档](https://drive.google.com/drive/folders/1Jrl9JqEiwZp-uciXO_jMrVMGY4zlBnNd) 中的 `audio_test.tar.gz` 和 `image_mulframe_test.tar.gz`，可将它们放在 `data/archives/`，用以下命令提取实验需要的片段，再给下一步的第二条命令追加 `--data outputs/mixed_media`。

```bash
python -B experiments/mixed/tools/prepare_inputs.py . data/archives outputs/mixed_transfer
mkdir -p outputs/mixed_media
tar -xf outputs/mixed_transfer/inputs.tar -C outputs/mixed_media
```

3. 在仓库根目录执行以下命令。第一条仅验证 Git 快照。第二条同时检查权重、7,178 个媒体文件并创建工作目录。可用 `--data`、`--ckpt` 指定其他目录，或用 `--output` 创建另一份实验。脚本拒绝覆盖已有目录。

```bash
python -B experiments/mixed/prepare.py --check
python -B experiments/mixed/prepare.py
cd outputs/mixed_supplement
python -B tools/check_routing.py
bash tools/reproduce.sh
cat outputs/reproduction/reproduction.json
```

4. 查看同机原版与仓库表的差异，再继续运行。带日志重跑的 44 行计数必须与同机原版完全一致，之后才会执行补充实验。完成后生成统计表及两张额外诊断表。

```bash
bash tools/run_stages.sh
python -B review/diagnostics.py
```

工作目录里的 `metadata/plan.json` 保存实验设计，`outputs/raw/` 保存逐条预测和路由，`analysis/` 保存统计与校验结果。可用 `python -B tools/analyze.py` 从完整的运行记录重新计算分析表。中断后可在已有工作目录恢复 `run_stages.sh`，保留首次原版输出。不要使用 Python 的 `-O` 选项，代码依靠断言检查一致性。

## 对照设计

- **原版和日志重跑**。每次用仓库里的 4 个方法跑 3 条流。两次计数对齐后只将带日志的一次用于补充分析。每个条件重置适配器和 Adam，流内保存状态。每个批次先计算计分用的预测，再更新模型。数据变换后的 FP32 张量暂存于 CPU，各方法重新执行推理与在线更新。
- **顺序与基线**。模型种子固定为 1，批大小为 64。顺序 1 使用原 CSV。顺序 2、3 用各自的随机种子在相同受损强度组合的槽位内重排片段，保留每个片段的受损状态和每批构成。所有方法共享排列。新增 24 项顺序对照、9 项 DASP 和 3 项 Source。Source 只跑顺序 1。
- **诊断和阈值**。6 项 Oracle 保留预测路由，仅在双侧分支把两路掩码替换为已知受损位置，不使用分类标签。6 项阈值消融仅在原顺序的两条均衡流上测试 0.01、0.025 和 0.10，复用默认的 0.05。
- **路由记录**。`flags` 是逐模态检测结果，`used` 是实际使用可塑特征的模态。编码为 0 无、1 音频、2 画面、3 双侧。若音频标记数超过 11 且画面标记数超过 9，批次进入双侧分支。Whole 处理整批，Clip 对任一模态被标记的片段适应两侧，Sample 分开选择模态。掩码只作用于双侧分支。
- **配对区间**。按原视频 ID 聚类抽样 5,000 次，固定随机种子 20261227。各次抽样共同保留同一视频的片段、顺序和损坏组合。合并流时在稀疏、均衡列表内分别抽样，保留各组计分权重。取第 2.5 和 97.5 百分位。区间只描述已观察到的适应轨迹，未重跑在线更新，也未作多重比较校正。
