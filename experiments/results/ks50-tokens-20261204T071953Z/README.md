# Token Reliability experiment — ks50-tokens-20261204T071953Z

本轮结论：尚未确认Token可靠性选择相对两个主对照的可靠整体收益。默认baseline和默认学习率未改，未提交Git或推送GitHub。

- 固定跨模态支持度候选：原六类三种子67.7591%，原版67.2002%、Plastic LR×4为67.7479%；相对×4仅+0.0113个百分点，95%配对区间[-0.1553,+0.1836]。
- 此前未用的Shot Noise 5级/音频高斯3级：候选66.2178%，原版66.1924%、×4为66.1585%；相对×4仅+0.0593个百分点，区间[-0.2033,+0.3218]。
- 原六类视觉相对×4下降0.3275、音频上升0.3500个百分点；排序比统一降权略好，但不足以抵消视觉损失。弱扰动稳定性方案也未证明优于简单对照。
- 46项评测全部完成，262个条件结果、381,846条预测；代码/结果/新增数据校验通过。主流程50.55分钟，峰值allocated显存3.735GiB。
- 详细中文分析与下一步见[项目状态快照](PROJECT_STATE.snapshot.md)。新条件已被观察，后续不能再声称它们未参与验证。

Kinetics50 single-modality corruptions. New execution; baseline code/defaults and historical results unchanged. No Git commit or push.

Audit: 46 completed evaluation jobs; 262 condition rows; 381,846 predictions; all clean predictions match the original baseline. No-op control matches all 3,486 development predictions.

Method: original modality gate; frozen cross-attention support or 2% RMS weak-input feature stability; top half damaged tokens weight 1, remainder 0.5, healthy tokens weight 1. Attention-key bias and/or normalized pooling. Scores and weights detached. Plastic LR x4; stable LR unchanged. Random and uniform controls match total weights and score-computation cost.

## Development (498 videos per condition, seed 1)

| Variant | Corrupt % | Video % | Audio % | Clean % | vs LR x4 pp |
|---|---:|---:|---:|---:|---:|
| baseline | 64.8260 | 56.3588 | 73.2932 | 81.9277 | -1.4056 |
| control | 64.8260 | 56.3588 | 73.2932 | 81.9277 | -1.4056 |
| plastic_lr4 | 66.2316 | 59.5047 | 72.9585 | 81.9277 | +0.0000 |
| support_pool | 66.6332 | 59.5047 | 73.7617 | 81.9277 | +0.4016 |
| support_attention | 66.2316 | 59.4378 | 73.0254 | 81.9277 | -0.0000 |
| support_both | 66.7001 | 59.5716 | 73.8286 | 81.9277 | +0.4685 |
| stability_pool | 66.9009 | 59.9063 | 73.8956 | 81.9277 | +0.6693 |
| stability_attention | 66.3320 | 59.5716 | 73.0924 | 81.9277 | +0.1004 |
| stability_both | 66.7336 | 59.6386 | 73.8286 | 81.9277 | +0.5020 |
| support_both_random | 66.5663 | 59.3708 | 73.7617 | 81.9277 | +0.3347 |
| support_both_uniform | 66.5328 | 59.3708 | 73.6948 | 81.9277 | +0.3012 |
| stability_pool_random | 66.8675 | 59.7055 | 74.0295 | 81.9277 | +0.6359 |
| stability_pool_uniform | 66.9009 | 59.7724 | 74.0295 | 81.9277 | +0.6693 |

Promotion requires at least +0.2 pp over both original and LR x4, +0.1 pp over both matched controls, and clean loss no more than 0.5 pp.

Frozen selection: support_both

## Original holdout: fixed seed-1 long-stream diagnostics

1,968 videos per condition; first 8 batches = 512, later = 1,456. These results do not change the frozen development selection.

| Variant | Corrupt % | Video % | Audio % | Clean % | First 8 % | Later % | Eval seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 67.0986 | 61.5684 | 72.6287 | 82.3171 | 63.7695 | 68.2692 | 99.5 | 3596.6 |
| plastic_lr4 | 67.4289 | 62.6186 | 72.2392 | 82.3171 | 65.2018 | 68.2120 | 106.8 | 3823.9 |
| support_both | 67.4712 | 62.3814 | 72.5610 | 82.3171 | 65.4948 | 68.1662 | 100.3 | 3823.2 |
| support_both_random | 67.2425 | 61.9749 | 72.5102 | 82.3171 | 65.0065 | 68.0288 | 99.9 | 3823.2 |
| support_both_uniform | 67.2595 | 61.9749 | 72.5440 | 82.3171 | 65.1367 | 68.0060 | 97.8 | 3823.2 |
| stability_pool | 67.3696 | 62.1612 | 72.5779 | 82.3171 | 65.5273 | 68.0174 | 99.7 | 3824.3 |
| stability_pool_random | 67.3103 | 62.1104 | 72.5102 | 82.3171 | 65.4948 | 67.9487 | 100.6 | 3824.3 |
| stability_pool_uniform | 67.3442 | 62.1443 | 72.5440 | 82.3171 | 65.4622 | 68.0060 | 100.4 | 3824.3 |

## Original confirmation (seeds 1/2/3)

| Variant | Corrupt % | Video % | Audio % | Clean % | First 8 % | Later % |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 67.2002 | 61.8733 | 72.5271 | 82.3171 | 64.6376 | 68.1013 |
| plastic_lr4 | 67.7479 | 63.1775 | 72.3182 | 82.3171 | 66.4714 | 68.1967 |
| support_both | 67.7591 | 62.8500 | 72.6682 | 82.3171 | 66.6016 | 68.1662 |
| support_both_random | 67.6011 | 62.5339 | 72.6682 | 82.3171 | 66.3520 | 68.0403 |
| support_both_uniform | 67.6406 | 62.5678 | 72.7134 | 82.3171 | 66.3303 | 68.1013 |

## Reserved confirmation (seeds 1/2/3)

| Variant | Corrupt % | Video % | Audio % | Clean % | First 8 % | Later % |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 66.1924 | 54.9627 | 77.4221 | 82.3171 | 63.9648 | 66.9757 |
| plastic_lr4 | 66.1585 | 55.2168 | 77.1003 | 82.3171 | 64.4531 | 66.7582 |
| support_both | 66.2178 | 54.9289 | 77.5068 | 82.3171 | 64.3880 | 66.8613 |
| support_both_random | 66.1416 | 54.9119 | 77.3713 | 82.3171 | 64.5833 | 66.6896 |
| support_both_uniform | 66.0908 | 54.8950 | 77.2866 | 82.3171 | 64.5508 | 66.6323 |

## Paired comparisons

Video-cluster bootstrap (5,000 resamples). Conditional on the observed online stream(s); one-seed diagnostics are not independent confirmation. No multiplicity correction.

| Suite / comparison | Seeds | Delta pp | 95% interval pp | First 8 delta pp | Later delta pp |
|---|---|---:|---|---:|---:|
| original:support_both-vs-baseline | [1, 2, 3] | +0.5589 | [+0.1862, +0.9232] | +1.9640 | +0.0649 |
| original:support_both-vs-plastic_lr4 | [1, 2, 3] | +0.0113 | [-0.1553, +0.1836] | +0.1302 | -0.0305 |
| original:support_both-vs-support_both_random | [1, 2, 3] | +0.1581 | [+0.0621, +0.2569] | +0.2496 | +0.1259 |
| original:support_both-vs-support_both_uniform | [1, 2, 3] | +0.1186 | [+0.0339, +0.2061] | +0.2713 | +0.0649 |
| original:stability_pool-vs-baseline | [1] | +0.2710 | [-0.2710, +0.8045] | +1.7578 | -0.2518 |
| original:stability_pool-vs-plastic_lr4 | [1] | -0.0593 | [-0.3133, +0.1863] | +0.3255 | -0.1946 |
| original:stability_pool-vs-stability_pool_random | [1] | +0.0593 | [-0.0423, +0.1609] | +0.0326 | +0.0687 |
| original:stability_pool-vs-stability_pool_uniform | [1] | +0.0254 | [-0.0847, +0.1355] | +0.0651 | +0.0114 |
| reserved:support_both-vs-baseline | [1, 2, 3] | +0.0254 | [-0.4743, +0.5251] | +0.4232 | -0.1145 |
| reserved:support_both-vs-plastic_lr4 | [1, 2, 3] | +0.0593 | [-0.2033, +0.3218] | -0.0651 | +0.1030 |
| reserved:support_both-vs-support_both_random | [1, 2, 3] | +0.0762 | [-0.0762, +0.2371] | -0.1953 | +0.1717 |
| reserved:support_both-vs-support_both_uniform | [1, 2, 3] | +0.1270 | [-0.0169, +0.2879] | -0.1628 | +0.2289 |

## Cost and evidence

Main scheduled evaluations: 50.55 min wall time on one RTX4090; data generation and smoke tests excluded. Peak PyTorch allocated memory: 3.73 GiB. Timing includes each process/model setup; compare evaluation-only times in the table for method overhead.

Reserved data: 3,936 generated files, each output and source hash reverified. Accuracy observed: True. If false, no reserved inference was run; conditions remain unused for model selection/evaluation.

Evidence: [protocol](protocol.json), [frozen selection](selection.json), [smoke tests](smoke.json), [audit and paired statistics](analysis.json), [per-condition CSV](results.csv), original per-job JSON/log files and [data manifest](reserved-data/data-manifest.json).

## Limitations

- Development and old holdout videos were reused from previous experiments.
- New reserved conditions, if evaluated, reuse existing holdout videos.
- Bootstrap resamples paired video IDs, conditional on observed online streams; it does not rerun adaptation.
- One-seed long-stream results are exploratory diagnostics, never a replacement selection set.
- Token weights use plastic LR x4; a standalone gain at original LR was not evaluated.
- No parameter sweep beyond the two fixed signals and three application sites in the preregistration.
- End-to-end timing includes data loading and is not an isolated kernel benchmark; original baseline has less diagnostic logging than the LR x4 reference.
