# VGGSound 音频LR4/视觉LR1补充

该补充由主矩阵开发结果启发，在VGG确认开始前单独登记。主矩阵结果保留。

| 阶段 | 方法 | 双损 % | 单损 % | 音频单损 % | 视觉单损 % |
|---|---|---:|---:|---:|---:|
| p5_dev | fallback_a4v1 | 15.327 | 44.741 | 34.844 | 54.639 |
| p5_dev | plus_a4v1 | 15.885 | 44.404 | 34.520 | 54.288 |

| 比较 | 条件 | 差异 pp | 95%配对区间 pp |
|---|---|---:|---|
| p5_dev/plus_a4v1-vs-fallback_a4v1 | dual | +0.557 | [+0.225, +0.908] |
| p5_dev/plus_a4v1-vs-fallback_a4v1 | single | -0.337 | [-0.674, -0.000] |
| p5_dev/plus_a4v1-vs-dual_lr4 | dual | +0.719 | [+0.360, +1.097] |
| p5_dev/plus_a4v1-vs-dual_lr4 | single | +0.040 | [-0.364, +0.458] |
| p5_dev/plus_a4v1-vs-plus | dual | +0.755 | [+0.252, +1.277] |
| p5_dev/plus_a4v1-vs-plus | single | +0.067 | [-0.405, +0.526] |

区间条件于既有视频、单种子适应轨迹；不重新适应，未作多重比较校正。

开发门槛通过：False

{"evaluations": 2, "conditions": 32, "instances": 39552, "batches": 640, "optimizer_steps": 600, "calibrations": 24, "matched_inputs_and_clean_parity": true}
