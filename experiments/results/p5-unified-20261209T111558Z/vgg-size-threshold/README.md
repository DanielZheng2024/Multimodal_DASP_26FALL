# VGG实际批大小阈值修复：实测

补充由开发集尾批诊断启发，VGG确认开始前登记；原主矩阵结果不变。

| 阶段 | 方法 | 双损 % | 单损 % |
|---|---|---:|---:|
| p5_dev | size_lr4 | 15.093 | 44.377 |
| p5_dev | size_plus | 15.552 | 44.337 |
| p5_confirm | size_plus | 16.748 | 46.238 |

| 与匹配对照比较 | 条件 | 差异 pp | 95%配对区间 pp |
|---|---|---:|---|
| p5_dev/size_lr4-vs-fallback_lr4 | dual | -0.072 | [-0.288, +0.153] |
| p5_dev/size_lr4-vs-fallback_lr4 | single | -0.013 | [-0.040, +0.000] |
| p5_dev/size_plus-vs-plus | dual | +0.423 | [+0.198, +0.656] |
| p5_dev/size_plus-vs-plus | single | +0.000 | [+0.000, +0.000] |
| p5_confirm/size_plus-vs-plus | dual | +0.360 | [+0.144, +0.584] |
| p5_confirm/size_plus-vs-plus | single | +0.000 | [+0.000, +0.000] |

选择：size_plus

既有确认集、单种子；视频配对区间条件于已观察流，不重新适应，未作多重比较校正。

{"evaluations": 3, "conditions": 48, "instances": 59328, "batches": 960, "optimizer_steps": 900, "calibrations": 48, "actual_batch_size_thresholds_verified": true, "matched_inputs_and_clean_parity": true}
