# Kinetics50 experiment archive

本文记录Token阶段的历史发布。下文“未合并”等描述限于当时状态；2026-12-11用户授权合并 `exp_dual_continual`，其继承的历史归档已进入main。当前方案见[主线结果](VALIDATED_RESULTS.md)和[分支索引](BRANCHES.md)。

本实验分支由用户于2026-12-04授权建立：`codex/token-reliability-results-20261204`。它收录当前Token可靠性实验、必要的历史评测辅助代码，以及此前的结果记录。默认DASP算法与学习率保持不变，分支未合并到`main`。

最新结论和限制见[PROJECT_STATE.md](../PROJECT_STATE.md)。本轮没有确认Token方法相对原版DASP和Plastic LR ×4两个对照的可靠整体优势。

| 归档 | 内容与证据范围 |
|---|---|
| [原始Baseline](../experiments/results/baseline-B-20261201T142133Z/README.md) | 已发布的Source/DASP复现；历史文件未修改 |
| [Single](../experiments/results/ks50-single-20261130T070138Z/README.md) | 初始阈值、KL权重和概率融合探索 |
| [Adaptation](../experiments/results/ks50-adaptation-20261201T155139Z/README.md) | 跨模态指导、样本筛选和适配器形式 |
| [Dynamics](../experiments/results/ks50-dynamics-20261201T161220Z/README.md) | 学习率、更新动力学、步长限制及后续确认 |
| [Methods](../experiments/results/ks50-methods-20261202T154213Z/README.md) | 梯度锚定、关系约束及上下文方法 |
| [Pairing](../experiments/results/ks50-pairing-20261202T155915Z/README.md) | 模态配对、条件输入及三种子确认 |
| [Fusion](../experiments/results/ks50-fusion-20261202T162912Z/README.md) | 单向保护、软保护和隔离融合 |
| [Tokens](../experiments/results/ks50-tokens-20261204T071953Z/README.md) | 本轮46项新评测：两种评分、作用位置消融、主对照、随机/统一降权，以及新条件确认 |

## 本轮实现与运行边界

- [ks50_tokens.py](../experiments/ks50_tokens.py)是独立实验入口；候选只在独立配置中采用Plastic LR ×4。
- [run_ks50_tokens.py](../experiments/run_ks50_tokens.py)执行预登记的开发筛选、单种子长流诊断和通过门槛后的三种子确认。
- [smoke_ks50_tokens.py](../experiments/smoke_ks50_tokens.py)检查先预测后更新、干净条件不变、重置、权重总量及梯度路径。
- [prepare_ks50_token_reserved.py](../experiments/prepare_ks50_token_reserved.py)按固定逐视频种子生成预留损坏；已存在目标文件会拒绝覆盖。
- [summarize_ks50_tokens.py](../experiments/summarize_ks50_tokens.py)审计完整运行并生成逐条件表与配对统计。
- 这五个文件复用`ks50_single.py`、`ks50_adaptation.py`、`ks50_dynamics.py`、`ks50_mechanisms.py`。这些辅助文件包含旧实验分支，当前Token实验只使用其明确配置的baseline路径、评测和记录能力；没有把旧机制叠加到Token方法。

完整历史运行的命令、参数、拆分、种子和代码快照保存在对应归档中。本轮权威冻结配置为[protocol.json](../experiments/results/ks50-tokens-20261204T071953Z/protocol.json)，选择结果为[selection.json](../experiments/results/ks50-tokens-20261204T071953Z/selection.json)。运行器需要已配置的数据、检查点及预登记文件，不是下载数据后直接执行的一键入口；可移植的baseline运行说明仍为[BASELINE.md](BASELINE.md)。

本轮使用Kinetics50每条件498个开发视频、1,968个留出视频，batch64、无标签在线适应、每域重置、先预测后更新。两种新损坏现已评估，不能再作为未观察条件用于后续调参。完整协议和局限见项目状态及归档报告。

## 归档完整性与发布清单

- 所有已纳入的历史/当前结果文件保留原字节，Git禁用此目录的换行转换。原始代码快照也保持原字节；仓库入口代码遵循仓库的一般文本规则。
- 进程PID文件、进程控制JSON和启动状态文件不纳入Git。数据媒体、模型权重、SSH辅助文件和本地环境同样不发布。
- [experiment-publication.json](experiment-publication.json)列出本分支纳入的文件、SHA-256及有意省略的运行状态文件。旧归档内的原始manifest可能仍列出这些省略项；这不是日志丢失或指标修改，应结合发布清单核对。
- 本轮归档中的`PROJECT_STATE.snapshot.md`及README保留实验完成当时“尚未提交”的事实；用户在实验完成后追加了建立分支的授权。当前发布范围以仓库根目录的`PROJECT_STATE.md`和本页为准。
- 较早结果是历史测量，本次只归档并检查文件完整性，没有重新执行这些旧实验。发布版baseline新入口仍未做完整GPU重跑，不能将本轮实验入口的结果替代该验证。
