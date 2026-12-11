# 状态感知双损步长：实测

开发晋级：True；计划矩阵完成：True。

| 数据集 | 阶段 | 种子 | 方法 | 双损 % | 单损 % | 音频 % | 视觉 % |
|---|---|---:|---|---:|---:|---:|---:|
| vggsound | state_dev_s5 | 1 | baseline | 12.531 | 44.215 | 33.792 | 54.639 |
| vggsound | state_dev_s5 | 1 | dual_lr4 | 15.165 | 44.377 | 34.844 | 53.910 |
| vggsound | state_dev_s5 | 1 | size_plus | 15.561 | 44.323 | 34.385 | 54.261 |
| vggsound | state_dev_s5 | 1 | state_no_ln | 15.399 | 44.229 | 33.792 | 54.666 |
| vggsound | state_dev_s5 | 1 | fixed_a4 | 16.082 | 44.404 | 34.520 | 54.288 |
| vggsound | state_dev_s5 | 1 | state_plus | 16.082 | 44.337 | 34.385 | 54.288 |
| vggsound | state_confirm_s5 | 1 | baseline | 13.628 | 46.036 | 34.924 | 57.147 |
| vggsound | state_confirm_s5 | 1 | dual_lr4 | 16.217 | 45.672 | 34.790 | 56.553 |
| vggsound | state_confirm_s5 | 1 | size_plus | 16.748 | 46.238 | 35.572 | 56.904 |
| vggsound | state_confirm_s5 | 1 | state_no_ln | 16.136 | 46.036 | 34.924 | 57.147 |
| vggsound | state_confirm_s5 | 1 | state_plus | 17.251 | 46.238 | 35.572 | 56.904 |
| vggsound | state_confirm_s5 | 2 | baseline | 13.242 | 45.712 | 34.493 | 56.931 |
| vggsound | state_confirm_s5 | 2 | dual_lr4 | 16.388 | 45.901 | 34.655 | 57.147 |
| vggsound | state_confirm_s5 | 2 | size_plus | 16.712 | 46.009 | 35.167 | 56.850 |
| vggsound | state_confirm_s5 | 2 | state_no_ln | 16.352 | 45.631 | 34.331 | 56.931 |
| vggsound | state_confirm_s5 | 2 | state_plus | 17.089 | 45.901 | 34.978 | 56.823 |
| vggsound | state_confirm_s5 | 3 | baseline | 13.457 | 45.685 | 34.601 | 56.769 |
| vggsound | state_confirm_s5 | 3 | dual_lr4 | 16.073 | 46.049 | 35.491 | 56.607 |
| vggsound | state_confirm_s5 | 3 | size_plus | 16.631 | 45.887 | 35.167 | 56.607 |
| vggsound | state_confirm_s5 | 3 | state_no_ln | 15.992 | 45.618 | 34.466 | 56.769 |
| vggsound | state_confirm_s5 | 3 | state_plus | 16.819 | 45.860 | 35.113 | 56.607 |
| ks50 | state_confirm_s5 | 1 | dual_lr4 | 36.303 | 67.429 | 72.239 | 62.619 |
| ks50 | state_confirm_s5 | 1 | state_plus | 38.934 | 67.996 | 72.561 | 63.432 |
| ks50 | state_confirm_s5 | 2 | dual_lr4 | 36.444 | 68.072 | 72.425 | 63.720 |
| ks50 | state_confirm_s5 | 2 | state_plus | 39.262 | 68.564 | 72.612 | 64.516 |
| ks50 | state_confirm_s5 | 3 | dual_lr4 | 36.551 | 67.725 | 72.307 | 63.144 |
| ks50 | state_confirm_s5 | 3 | state_plus | 39.651 | 68.216 | 72.747 | 63.686 |
| vggsound | state_expand_s3 | 1 | dual_lr4 | 27.544 | 49.447 | 40.534 | 58.360 |
| vggsound | state_expand_s3 | 1 | size_plus | 29.234 | 49.933 | 41.370 | 58.495 |
| vggsound | state_expand_s3 | 1 | state_plus | 29.459 | 49.946 | 41.397 | 58.495 |
| ks50 | state_expand_s3 | 1 | dual_lr4 | 53.946 | 72.476 | 73.764 | 71.189 |
| ks50 | state_expand_s3 | 1 | state_plus | 56.092 | 73.188 | 74.238 | 72.138 |
| vggsound | state_expand_s4 | 1 | dual_lr4 | 21.530 | 47.451 | 37.460 | 57.443 |
| vggsound | state_expand_s4 | 1 | size_plus | 22.834 | 48.004 | 38.350 | 57.659 |
| vggsound | state_expand_s4 | 1 | state_plus | 23.157 | 47.991 | 38.350 | 57.632 |
| ks50 | state_expand_s4 | 1 | dual_lr4 | 46.127 | 69.995 | 72.967 | 67.022 |
| ks50 | state_expand_s4 | 1 | state_plus | 48.566 | 70.503 | 73.255 | 67.751 |

| 比较 | 种子 | 条件 | 差异 pp | 95%配对区间 pp |
|---|---|---|---:|---|
| ks50/state_confirm_s5/state_plus-vs-dual_lr4 | [1, 2, 3] | dual | +2.849 | [+2.433, +3.258] |
| ks50/state_confirm_s5/state_plus-vs-dual_lr4 | [1, 2, 3] | single | +0.517 | [+0.231, +0.799] |
| ks50/state_expand_s3/state_plus-vs-dual_lr4 | [1] | dual | +2.145 | [+1.649, +2.648] |
| ks50/state_expand_s3/state_plus-vs-dual_lr4 | [1] | single | +0.711 | [+0.288, +1.135] |
| ks50/state_expand_s4/state_plus-vs-dual_lr4 | [1] | dual | +2.439 | [+1.886, +2.976] |
| ks50/state_expand_s4/state_plus-vs-dual_lr4 | [1] | single | +0.508 | [+0.085, +0.932] |
| vggsound/state_confirm_s5/state_plus-vs-baseline | [1, 2, 3] | dual | +3.611 | [+3.050, +4.207] |
| vggsound/state_confirm_s5/state_plus-vs-baseline | [1, 2, 3] | single | +0.189 | [-0.103, +0.494] |
| vggsound/state_confirm_s5/state_plus-vs-dual_lr4 | [1, 2, 3] | dual | +0.827 | [+0.530, +1.133] |
| vggsound/state_confirm_s5/state_plus-vs-dual_lr4 | [1, 2, 3] | single | +0.126 | [-0.310, +0.575] |
| vggsound/state_confirm_s5/state_plus-vs-size_plus | [1, 2, 3] | dual | +0.357 | [-0.012, +0.731] |
| vggsound/state_confirm_s5/state_plus-vs-size_plus | [1, 2, 3] | single | -0.045 | [-0.081, -0.009] |
| vggsound/state_confirm_s5/state_plus-vs-state_no_ln | [1, 2, 3] | dual | +0.893 | [+0.611, +1.181] |
| vggsound/state_confirm_s5/state_plus-vs-state_no_ln | [1, 2, 3] | single | +0.238 | [-0.045, +0.530] |
| vggsound/state_dev_s5/state_plus-vs-baseline | [1] | dual | +3.551 | [+2.823, +4.324] |
| vggsound/state_dev_s5/state_plus-vs-baseline | [1] | single | +0.121 | [-0.256, +0.499] |
| vggsound/state_dev_s5/state_plus-vs-dual_lr4 | [1] | dual | +0.917 | [+0.485, +1.366] |
| vggsound/state_dev_s5/state_plus-vs-dual_lr4 | [1] | single | -0.040 | [-0.607, +0.539] |
| vggsound/state_dev_s5/state_plus-vs-size_plus | [1] | dual | +0.521 | [-0.018, +1.079] |
| vggsound/state_dev_s5/state_plus-vs-size_plus | [1] | single | +0.013 | [+0.000, +0.040] |
| vggsound/state_dev_s5/state_plus-vs-state_no_ln | [1] | dual | +0.683 | [+0.288, +1.106] |
| vggsound/state_dev_s5/state_plus-vs-state_no_ln | [1] | single | +0.108 | [-0.256, +0.485] |
| vggsound/state_dev_s5/state_plus-vs-fixed_a4 | [1] | dual | +0.000 | [-0.027, +0.027] |
| vggsound/state_dev_s5/state_plus-vs-fixed_a4 | [1] | single | -0.067 | [-0.526, +0.405] |
| vggsound/state_expand_s3/state_plus-vs-dual_lr4 | [1] | dual | +1.915 | [+1.447, +2.427] |
| vggsound/state_expand_s3/state_plus-vs-dual_lr4 | [1] | single | +0.499 | [-0.027, +1.038] |
| vggsound/state_expand_s3/state_plus-vs-size_plus | [1] | dual | +0.225 | [-0.333, +0.791] |
| vggsound/state_expand_s3/state_plus-vs-size_plus | [1] | single | +0.013 | [+0.000, +0.040] |
| vggsound/state_expand_s4/state_plus-vs-dual_lr4 | [1] | dual | +1.627 | [+1.213, +2.068] |
| vggsound/state_expand_s4/state_plus-vs-dual_lr4 | [1] | single | +0.539 | [+0.000, +1.106] |
| vggsound/state_expand_s4/state_plus-vs-size_plus | [1] | dual | +0.324 | [-0.252, +0.899] |
| vggsound/state_expand_s4/state_plus-vs-size_plus | [1] | single | -0.013 | [-0.040, +0.000] |

## 审计与范围

{"evaluations": 37, "planned_evaluations": 37, "conditions": 592, "instances": 848832, "batches": 13600, "optimizer_steps": 12539, "calibrations": 437, "max_calibration_relative_error": 0.04968493207653313, "lr_and_threshold_batches_verified": 7920, "input_hashes_verified": 64, "clean_prediction_parity": true, "development_decision_recomputed": true, "matrix_complete": true, "missing_evaluations": []}

既有视频、既有severity3/4路由诊断；不是全新盲测。区间按同视频的所有种子和条件聚类5000次，条件于已观察适应流，未作多重比较校正。
KS50未改变学习率配置，是原组合的回归。逐条件负收益见analysis.json和results.csv。未运行P6。
