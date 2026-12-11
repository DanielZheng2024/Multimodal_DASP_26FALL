# 仓库文件范围与合并行数

2026-12-11按用户要求整理main。运行算法、原版默认参数和实验评分均未改变；原始文件在本地及固定历史提交中保留，清理没有改写Git历史。

当前跟踪文件从1,653个减为155个，内容从319.41 MB减为约28.98 MB（十进制，不含Git历史及被忽略的本地文件）。通过导出暂存树构造独立目录，确认不含原始预测时仍能完成45份证据、运行指纹、37项汇总和66项调度检查。

## 那次12M行是什么

相对第一父提交，合并 `c0c3302` 实际新增12,472,224行、删除99行，涉及1,349个文件。Git显示文本差异总行数，不区分程序、JSON数组和日志。

| 内容 | 新增行数 |
| --- | ---: |
| 实验JSON：预测、标签、样本ID、批次状态、梯度/路由统计、媒体清单等 | 12,341,444 |
| 归档内重复源码和输入快照 | 100,178 |
| 归档日志 | 6,930 |
| 其他归档说明、CSV等 | 7,916 |
| 归档之外的Python源码，包括历史研究脚本 | 7,303 |
| 归档之外的文档、配置及发布清单 | 8,453 |

归档共占新增行数99.87%。这些数据分批、分条件、分种子重复记录，加上JSON数组逐项换行，产生很大的行数；它们不是新增了1,200万行算法。此前整分支合并把完整实验记录一并带入main，主线范围过宽，本次据此精简。

## 当前保留与移出范围

- 主线保留最终 `state_plus`、匹配对照、旧dual/LN入口及其导入依赖；原版baseline、模型、配置和生成损坏所需素材继续保留。
- 45份原字节证据保留在 `experiments/results/`，共2,400,762字节：baseline、第三轮、P5和最终状态步长的汇总、统计、协议、阈值及清单。完整保留列表和SHA见[repository-layout.json](repository-layout.json)。
- 1,425份逐样本/逐批JSON、日志、代码快照和旧归档停止跟踪，共289,997,984字节；本地副本不删除，gitignore只允许上述保留文件进入主线。
- 76个研究阶段的独立扫描/恢复/诊断脚本、旧运行说明或重复文档从main移除；固定归档提交保留它们。更新了现有说明中的链接，避免依赖主线已移除路径。
- 保留文件的原始清单不重写。旧publication清单描述当时的完整发布；当前子集由repository-layout明确列出，两者含义不同。

## 查看完整记录与重做完整审计

[清理前完整提交 c0c3302](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/c0c330231ed6f58c7c1ddecfdf527fce5b7a2c3a)保留全部已发布代码和原始结果，实验主分支为[exp_dual_continual](https://github.com/DanielZheng2024/Multimodal_DASP_26FALL/tree/exp_dual_continual)。逐样本内容不必重新上传到main。

若要重做逐样本完整审计，在单独的克隆中检出上述固定提交，运行其中的 `experiments/verify_final_publication.py`、`experiments/verify_publication.py` 和 `experiments/baseline/verify_results.py`。原分析器和冻结协议也位于该提交。roadmap原文与私有压缩包不在发布范围内，历史清单中有对应省略说明。

当前main运行 `python experiments/verify_publication.py`：核对保留文件SHA、CSV计数/均值、冻结运行代码、31项确认/扩展矩阵、原dual/LN入口、调度及输出保护。当前检查不重算逐样本预测、bootstrap或外部媒体哈希；[检查记录](repository-validation-20261211.json)明确这一范围。[此前完整审计记录](publication-validation-20261211.json)保持原字节。

这是当前分支文件的精简，旧提交及Git对象仍保留，因此此前merge页面仍会显示12M行，已有 `.git` 历史大小不会因本次删除而立即缩小。只需要最新代码时可浅克隆main；没有进行强推或历史重写。
