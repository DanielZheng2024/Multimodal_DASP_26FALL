# P5 DASP++ 实测结果

全部方法先预测、后更新，每条件重置，B64，seed1。九双损、六单损及干净。
开发/确认视频分割互斥，但确认视频已参与历史研究；本轮不是全新独立测试。

| 数据集 | 阶段 | 方法 | 双损 % | 单损 % | 音频单损 % | 视觉单损 % | 干净 % |
|---|---|---|---:|---:|---:|---:|---:|
| ks50 | p5_dev | source | 24.208 | 60.910 | 70.750 | 51.071 | 81.928 |
| ks50 | p5_dev | baseline | 29.473 | 64.826 | 73.293 | 56.359 | 81.928 |
| ks50 | p5_dev | plastic_lr4 | 32.575 | 66.265 | 73.025 | 59.505 | 81.928 |
| ks50 | p5_dev | pta | 26.261 | 62.115 | 70.884 | 53.347 | 82.329 |
| ks50 | p5_dev | dual_lr4 | 33.556 | 66.232 | 72.959 | 59.505 | 81.928 |
| ks50 | p5_dev | ln4_p3_modality_lr | 30.991 | 66.667 | 73.427 | 59.906 | 81.928 |
| ks50 | p5_dev | fallback_lr4 | 33.556 | 66.265 | 73.025 | 59.505 | 81.928 |
| ks50 | p5_dev | fallback_soft_legacy_lr4 | 33.177 | 66.198 | 72.959 | 59.438 | 81.928 |
| ks50 | p5_dev | fallback_soft_entropy_lr4 | 33.423 | 66.232 | 72.959 | 59.505 | 81.928 |
| ks50 | p5_dev | fallback_modality_lr | 33.534 | 66.399 | 73.293 | 59.505 | 81.928 |
| ks50 | p5_dev | plus | 34.538 | 66.667 | 73.427 | 59.906 | 81.928 |
| ks50 | p5_dev | plus_entropy | 34.382 | 66.667 | 73.427 | 59.906 | 81.928 |
| ks50 | p5_confirm | source | 23.374 | 60.976 | 69.699 | 52.253 | 82.317 |
| ks50 | p5_confirm | baseline | 33.153 | 67.107 | 72.646 | 61.568 | 82.317 |
| ks50 | p5_confirm | plastic_lr4 | 34.451 | 67.429 | 72.239 | 62.619 | 82.317 |
| ks50 | p5_confirm | pta | 30.025 | 64.228 | 70.173 | 58.283 | 82.317 |
| ks50 | p5_confirm | dual_lr4 | 36.320 | 67.429 | 72.239 | 62.619 | 82.317 |
| ks50 | p5_confirm | ln4_p3_modality_lr | 34.355 | 67.988 | 72.561 | 63.415 | 82.317 |
| ks50 | p5_confirm | fallback_lr4 | 36.309 | 67.420 | 72.222 | 62.619 | 82.317 |
| ks50 | p5_confirm | fallback_modality_lr | 37.077 | 67.632 | 72.646 | 62.619 | 82.317 |
| ks50 | p5_confirm | plus | 38.934 | 68.005 | 72.561 | 63.449 | 82.317 |
| vggsound | p5_dev | source | 7.309 | 40.035 | 26.052 | 54.018 | 61.650 |
| vggsound | p5_dev | baseline | 12.531 | 44.215 | 33.792 | 54.639 | 61.650 |
| vggsound | p5_dev | plastic_lr4 | 13.718 | 44.377 | 34.817 | 53.937 | 61.650 |
| vggsound | p5_dev | pta | 11.129 | 42.233 | 30.475 | 53.991 | 61.246 |
| vggsound | p5_dev | dual_lr4 | 15.165 | 44.364 | 34.817 | 53.910 | 61.650 |
| vggsound | p5_dev | ln4_p3_modality_lr | 13.269 | 44.175 | 34.385 | 53.964 | 61.650 |
| vggsound | p5_dev | fallback_lr4 | 15.165 | 44.391 | 34.844 | 53.937 | 61.650 |
| vggsound | p5_dev | fallback_soft_legacy_lr4 | 15.183 | 44.377 | 34.844 | 53.910 | 61.650 |
| vggsound | p5_dev | fallback_soft_entropy_lr4 | 15.210 | 44.377 | 34.817 | 53.937 | 61.650 |
| vggsound | p5_dev | fallback_modality_lr | 14.347 | 44.215 | 33.792 | 54.639 | 61.650 |
| vggsound | p5_dev | plus | 15.129 | 44.337 | 34.385 | 54.288 | 61.650 |
| vggsound | p5_dev | plus_entropy | 15.174 | 44.337 | 34.385 | 54.288 | 61.650 |
| vggsound | p5_confirm | source | 7.632 | 41.424 | 26.672 | 56.176 | 64.078 |
| vggsound | p5_confirm | baseline | 13.619 | 46.036 | 34.924 | 57.147 | 64.078 |
| vggsound | p5_confirm | plastic_lr4 | 14.824 | 45.672 | 34.790 | 56.553 | 64.078 |
| vggsound | p5_confirm | pta | 11.875 | 43.986 | 31.931 | 56.041 | 63.997 |
| vggsound | p5_confirm | dual_lr4 | 16.217 | 45.672 | 34.790 | 56.553 | 64.078 |
| vggsound | p5_confirm | ln4_p3_modality_lr | 14.563 | 45.847 | 35.572 | 56.122 | 64.078 |
| vggsound | p5_confirm | fallback_lr4 | 16.199 | 45.658 | 34.790 | 56.526 | 64.078 |
| vggsound | p5_confirm | fallback_modality_lr | 15.255 | 46.036 | 34.924 | 57.147 | 64.078 |
| vggsound | p5_confirm | plus | 16.388 | 46.238 | 35.572 | 56.904 | 64.078 |

## 固定主方案确认差异

| 数据集 | 对照 | 条件 | 差异 pp | 95% 配对区间 pp |
|---|---|---|---:|---|
| ks50 | baseline | dual | +5.781 | [+4.985, +6.628] |
| ks50 | baseline | single | +0.898 | [+0.440, +1.363] |
| ks50 | plastic_lr4 | dual | +4.483 | [+3.833, +5.155] |
| ks50 | plastic_lr4 | single | +0.576 | [+0.152, +0.999] |
| ks50 | dual_lr4 | dual | +2.614 | [+2.083, +3.173] |
| ks50 | dual_lr4 | single | +0.576 | [+0.152, +0.999] |
| ks50 | fallback_modality_lr | dual | +1.857 | [+1.434, +2.298] |
| ks50 | fallback_modality_lr | single | +0.373 | [+0.085, +0.661] |
| ks50 | ln4_p3_modality_lr | dual | +4.579 | [+3.896, +5.279] |
| ks50 | ln4_p3_modality_lr | single | +0.017 | [-0.017, +0.051] |
| vggsound | baseline | dual | +2.769 | [+2.247, +3.308] |
| vggsound | baseline | single | +0.202 | [-0.175, +0.593] |
| vggsound | plastic_lr4 | dual | +1.564 | [+1.043, +2.095] |
| vggsound | plastic_lr4 | single | +0.566 | [-0.013, +1.173] |
| vggsound | dual_lr4 | dual | +0.171 | [-0.405, +0.773] |
| vggsound | dual_lr4 | single | +0.566 | [-0.000, +1.160] |
| vggsound | fallback_modality_lr | dual | +1.133 | [+0.728, +1.528] |
| vggsound | fallback_modality_lr | single | +0.202 | [-0.175, +0.593] |
| vggsound | ln4_p3_modality_lr | dual | +1.825 | [+1.393, +2.274] |
| vggsound | ln4_p3_modality_lr | single | +0.391 | [+0.054, +0.742] |

## 审计与限制

{"evaluations": 42, "conditions": 672, "instances": 794304, "batches": 12720, "optimizer_steps": 10530, "calibrations": 203, "max_calibration_relative_error": 0.04987373049147381, "peak_MiB": 14856.67041015625, "input_hashes_verified": 57, "all_clean_predictions_equal_source_except_pta": true, "analysis_script_sha256": "4a481b37f4dc5d0b8f2de4b0eff1bb74f780c19153f6b6b78860e60dc8d29c29"}

区间按视频聚类重采样5000次，条件于单种子在线轨迹，不重新适应；未作多重比较校正。
只做 P5；未运行 P6 mixed_domains、小batch或新一轮连续域软重置。
完整逐样本与逐批记录见各评测JSON，逐条件结果见results.csv，配对区间见analysis.json。
