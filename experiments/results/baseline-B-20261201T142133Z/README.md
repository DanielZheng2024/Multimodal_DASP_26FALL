**服务器 B baseline 实验记录**

覆盖已准备的六种五级单模态损坏，并评测干净数据。Kinetics50 每项使用全部 2,466 条样本，VGGSound 每项使用全部 14,046 条样本。每项运行一次，随机种子为 1。

所有准确率均为 Top-1 百分比。六种损坏的平均值采用等权计算，增益使用未四舍五入的数值计算。

| 条件 | Kinetics50 Source | Kinetics50 DASP | VGGSound Source | VGGSound DASP |
|---|---:|---:|---:|---:|
| 干净 | 82.24 | 82.24 | 63.24 | 63.24 |
| 画面高斯噪声 | 48.66 | 53.45 | 52.95 | 54.49 |
| 玻璃模糊 | 60.79 | 68.57 | 57.21 | 57.83 |
| 画面雾化 | 46.59 | 63.91 | 55.43 | 57.32 |
| 音频高斯噪声 | 74.33 | 75.02 | 37.20 | 42.65 |
| 音频车流声 | 65.17 | 71.09 | 21.22 | 36.88 |
| 音频雨声 | 70.24 | 72.10 | 21.79 | 35.17 |
| 六种损坏平均 | 60.96 | 67.36 | 40.97 | 47.39 |

DASP 相对 Source 的平均增益在 Kinetics50 上为 6.3936 个百分点，在 VGGSound 上为 6.4229 个百分点。

- 评测设置为 `reset_each_shift`，每种损坏开始时重置模型和优化器。批大小 64，加载进程数 4，使用混合精度和仓库默认的 cuDNN 设置。
- DASP 使用默认超参数。两套数据的冗余差阈值均为 0.05，KL 权重均为 1.0。Kinetics50 的熵权重为 0.5，VGGSound 为 0.8。现有可选观察回调的参数为 `None`。
- VGGSound 的车流声和雨声通过 `prep/run_dual.py` 调用原有音频叠加函数，在读取时生成并计算频谱。此前已验证其与落盘处理的等价性。
- 新增运行和记录脚本位于本次日志目录，负责组织评测、检查数据读取及预测值，并记录逐条件答对数、准确率、耗时和显存。

8 个评测进程的墙钟时间合计为 28.13 分钟，包含模型加载与数据处理。PyTorch 记录的显存分配峰值为 3.51 GiB。

与 A 上此前的 Kinetics50 六种损坏实验相比，DASP 六项结果均一致。Source 的音频高斯噪声多答对 1 条，玻璃模糊和雨声各少答对 1 条。每项差异约为 0.0406 个百分点，详细计数保存在比较记录中。

28 项评测的样本数均与清单一致，数据读取和预测有限值检查通过。模型权重、噪声音频、代码和样本清单的哈希在评测结束后复核通过。

服务器日志目录为 `/workspace/DASP/logs/baseline-B-20261201T142133Z`。运行环境为 `/workspace/DASP/.venv`。

[逐项结果 CSV](<D:/PKU/PKU Matters/26Fall/Multimodal Learning/FinalProj/DASP/experiments/results/baseline-B-20261201T142133Z/results.csv>) · [完整命令](<D:/PKU/PKU Matters/26Fall/Multimodal Learning/FinalProj/DASP/experiments/results/baseline-B-20261201T142133Z/commands.json>) · [代码与权重指纹](<D:/PKU/PKU Matters/26Fall/Multimodal Learning/FinalProj/DASP/experiments/results/baseline-B-20261201T142133Z/provenance.json>) · [与 A 的结果比较](<D:/PKU/PKU Matters/26Fall/Multimodal Learning/FinalProj/DASP/experiments/results/baseline-B-20261201T142133Z/ks50_previous_comparison.json>)

