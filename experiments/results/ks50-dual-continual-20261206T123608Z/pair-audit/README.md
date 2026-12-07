# 六组未参与选型组合的固定机制诊断

固定dual_lr4与Source/DASP/×4/PTA；每条件1,968既有留出视频、seed1。补齐九组双损覆盖，不改变主流程选型，不据此调参。

| 方法 | 双损均值 % | 单损均值 % | 干净 % |
| --- | ---: | ---: | ---: |
| source | 23.281 | 60.976 | 82.317 |
| baseline | 32.021 | 67.107 | 82.317 |
| plastic_lr4 | 33.122 | 67.429 | 82.317 |
| pta | 29.895 | 64.228 | 82.317 |
| dual_lr4 | 36.137 | 67.429 | 82.317 |

按视频聚类配对bootstrap（5,000次）：

```json
{
  "baseline": {
    "dual": {
      "gain_pp": 4.115853658536586,
      "ci95_pp": [
        3.2179454607046067,
        5.022018970189702
      ],
      "videos": 1968,
      "seeds": [
        1
      ],
      "conditions_times_seeds": 6,
      "resampling": "5000 paired video-ID clusters; conditional on evaluated stream orders"
    },
    "single": {
      "gain_pp": 0.3218157181571816,
      "ci95_pp": [
        -0.2286585365853658,
        0.8638211382113822
      ],
      "videos": 1968,
      "seeds": [
        1
      ],
      "conditions_times_seeds": 6,
      "resampling": "5000 paired video-ID clusters; conditional on evaluated stream orders"
    }
  },
  "plastic_lr4": {
    "dual": {
      "gain_pp": 3.0149051490514904,
      "ci95_pp": [
        2.2781165311653115,
        3.7771002710027104
      ],
      "videos": 1968,
      "seeds": [
        1
      ],
      "conditions_times_seeds": 6,
      "resampling": "5000 paired video-ID clusters; conditional on evaluated stream orders"
    },
    "single": {
      "gain_pp": 0.0,
      "ci95_pp": [
        0.0,
        0.0
      ],
      "videos": 1968,
      "seeds": [
        1
      ],
      "conditions_times_seeds": 6,
      "resampling": "5000 paired video-ID clusters; conditional on evaluated stream orders"
    }
  },
  "pta": {
    "dual": {
      "gain_pp": 6.2415311653116525,
      "ci95_pp": [
        5.267615176151761,
        7.2241277100270995
      ],
      "videos": 1968,
      "seeds": [
        1
      ],
      "conditions_times_seeds": 6,
      "resampling": "5000 paired video-ID clusters; conditional on evaluated stream orders"
    },
    "single": {
      "gain_pp": 3.2012195121951215,
      "ci95_pp": [
        2.4983062330623302,
        3.9126016260162597
      ],
      "videos": 1968,
      "seeds": [
        1
      ],
      "conditions_times_seeds": 6,
      "resampling": "5000 paired video-ID clusters; conditional on evaluated stream orders"
    }
  }
}
```
