# POD/Ridge with neural residual correction / POD/Ridge 神经残差校正

## English

### Finding

Adding a neural residual corrector to POD/Ridge improved the pooled internal field error for three tested correctors, but the corrected models did not beat their direct-prediction counterparts. The FNO2D corrector did not improve on POD/Ridge: its field RMSE was **1.705 ± 0.222 K**, versus **1.685 K** for POD/Ridge alone. It improved over the matched normalized FNO2D reference (**1.933 ± 0.229 K**), but remained worse than the non-neural base. The FNO2D result was worse than POD/Ridge on **six of eight** held-out cases and was particularly weak for Parameter 1.

The strongest residual corrector was the dense field MLP at **1.037 ± 0.003 K**, followed by the Fourier-feature operator at **1.054 ± 0.043 K** and DeepONet at **1.136 ± 0.028 K**. Each improved on POD/Ridge, but each remained above its direct-prediction reference: **0.840 ± 0.019 K**, **0.867 ± 0.021 K**, and **1.014 ± 0.013 K**, respectively. The hybrid is therefore retained as an exploratory residual-learning result; no architecture or default checkpoint is promoted.

### Models and protocol

The base model is a rank-16 POD representation with Ridge regression (`alpha=1`). It predicts the temperature-field residual from the observed entry field and 11 archived conditions: nine controls plus two stage indicators. The neural corrector predicts the remaining field error. Its output is gated to zero at local time zero, so every corrected model preserves the observed entry field exactly.

Evaluation used the same four outer folds as the existing WP4 case-grouped screen. Each fold trained on six complete cases (24 field records) and validated on two complete cases (8 records), with one case from **Parameter 1** and one from **Parameter 2**. To avoid training the corrector on optimistic in-sample POD errors, each of the six outer training cases received a residual target from a POD/Ridge model fitted to the other five cases. The outer validation prediction used a POD/Ridge model fitted only to all six outer training cases.

All neural candidates used CPU float64, AdamW (`lr=1e-3`, weight decay `1e-5`), gradient clipping at `1.0`, three seeds (`20261121`, `20261122`, `20261123`) and 150 full-batch updates per fit. The FNO2D corrector used width 16, 6 temporal modes, 10 spatial modes and 3 spectral blocks, with 93,650 trainable parameters. The dense MLP used `213 → 128 → 128 → 10,100` (1,346,804 parameters). DeepONet used 85,696 parameters; the Fourier-feature operator used 88,256.

### Out-of-fold results

Values are the mean ± sample standard deviation of the pooled out-of-fold RMSE across three initialization seeds. The standard deviation measures seed variation, not uncertainty over a population of cases. POD/Ridge is deterministic and was evaluated once on the same outer folds.

| Predictor | Trainable parameters | Full field RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---:|---:|---:|---:|
| POD/Ridge base | — | **1.685** | 1.712 | 1.657 |
| POD/Ridge + FNO2D residual | 93,650 | 1.705 ± 0.222 | 1.708 ± 0.108 | 1.694 ± 0.360 |
| POD/Ridge + compact FNO2D residual | 6,546 | 1.705 ± 0.063 | 1.816 ± 0.091 | 1.583 ± 0.101 |
| POD/Ridge + dense MLP residual | 1,346,804 | **1.037 ± 0.003** | 1.088 ± 0.003 | **0.984 ± 0.005** |
| POD/Ridge + DeepONet residual | 85,696 | 1.136 ± 0.028 | 1.081 ± 0.038 | 1.188 ± 0.031 |
| POD/Ridge + Fourier-feature residual | 88,256 | 1.054 ± 0.043 | **1.057 ± 0.060** | 1.050 ± 0.026 |

For each model, Parameter 1 / Parameter 2 full-field RMSE was:

| Predictor | Parameter 1 (K) | Parameter 2 (K) |
|---|---:|---:|
| POD/Ridge base | 0.958 | 2.182 |
| POD/Ridge + FNO2D residual | 1.142 ± 0.106 | 2.123 ± 0.307 |
| POD/Ridge + compact FNO2D residual | 1.135 ± 0.136 | 2.124 ± 0.096 |
| POD/Ridge + dense MLP residual | 0.745 ± 0.009 | 1.264 ± 0.002 |
| POD/Ridge + DeepONet residual | 0.749 ± 0.021 | 1.421 ± 0.041 |
| POD/Ridge + Fourier-feature residual | 0.751 ± 0.021 | 1.287 ± 0.059 |

Parameter 1 and Parameter 2 are report-facing labels for the two archived parameter groups; this small cohort does not establish a causal material effect or unseen-material transfer. The Parameter 1 FNO2D score increased by **19.3%** over its POD/Ridge base, while the Parameter 2 score decreased by **2.7%**. This split explains why the pooled FNO2D result failed to improve despite a small gain in one group.

### Compact FNO2D follow-up

To test whether the reference corrector was oversized, a second run reduced FNO2D from width 16, 6 temporal modes, 10 spatial modes and 3 spectral blocks (**93,650 parameters**) to width 8, 4 temporal modes, 6 spatial modes and 2 blocks (**6,546 parameters**, 93.0% fewer). It retained the same four folds, cross-fitted POD targets, three seeds and 150 updates per fit. The compact model reached **1.705 ± 0.063 K** full-field RMSE against **1.685 K** for the unchanged POD/Ridge base. Its lower seed-to-seed spread did not translate into a lower mean error. SMA RMSE rose to **1.816 ± 0.091 K**, while HTF RMSE fell to **1.583 ± 0.101 K**. Field error increased over the POD/Ridge baseline on six of eight held-out cases, so reducing model size alone did not resolve the residual-correction failure. The compact branch remains exploratory and is not promoted.

The 12-fit follow-up took **13.7 minutes**. Its independent replay checked every checkpoint and recomputed the pooled out-of-fold metrics; the maximum prediction difference was **3.41 × 10⁻¹³ K**. No physical solver or official test labels were used.

A descriptive localization of those same out-of-fold predictions shows that the channel-level change is time-dependent. Over normalized time **0.0–0.2** after entry, HTF RMSE fell from **3.07 to 2.70 K** (−12.0%) and SMA RMSE changed from **1.31 to 1.29 K** (−1.5%). Over **0.6–1.0**, HTF RMSE rose from **0.54 to 0.85 K** (+56.5%) and SMA RMSE from **1.75 to 1.94 K** (+11.0%). The late HTF increase appeared in both report-facing parameter groups; Parameter 1 also had a late SMA increase (**0.89 to 1.43 K**). By archived stage, the HTF correction improved both Heat-rejection stage cycle blocks (−15.9% and −9.1%) and worsened both Cooling stage blocks (+8.7% and +10.9%). These are post hoc descriptions of the same eight-case cohort, not independent validation. They point to late-time, stage-dependent correction as the next WP4 hypothesis to test, while further uniform capacity reduction has no measured support.

### Late Cooling stage radial diagnosis

A verify-only replay localized the late HTF error to radial nodes 75–100 in Cooling stage. For **Parameter 2**, the mean outer-band RMSE over normalized time 0.6–1.0 was **1.490 K** for POD/Ridge in cycle 1 and **1.503 K** in cycle 2. The compact FNO2D, late-weighted FNO2D and fold-local learned gate remained between **1.836 and 2.053 K** across the two cycles:

| Predictor | Cycle 1 RMSE (K) | Cycle 1 correction alignment α | Cycle 2 RMSE (K) | Cycle 2 correction alignment α |
|---|---:|---:|---:|---:|
| POD/Ridge | **1.490** | — | **1.503** | — |
| Compact FNO2D residual | 2.053 | −0.517 | 1.870 | −0.570 |
| Late-weighted FNO2D residual | 1.985 | −0.592 | 1.858 | −0.542 |
| Fold-local learned gate | 2.000 | −0.548 | 1.836 | −0.598 |

Each score pools the existing four-fold, eight-case out-of-fold cohort and three neural seeds. The alignment statistic is the projection of the correction onto the direction that would cancel the POD/Ridge residual, divided by correction energy. Negative values mean the correction has a component in the same direction as the baseline error. All three residual variants therefore worsened this region on average; the late weight and learned gate did not repair it. This is descriptive evidence from the already examined cohort, not an independent test. Retain POD/Ridge as the reference for this region and do not promote the neural correction. Any future regional gate requires a separate, fold-safe selection protocol.

The localization recomputed **36** group–cycle–radius records from saved predictions, with zero training calls, zero solver calls and no official test-label access. See the [protocol](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/protocol.json), [summary](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/summary.json), [verification](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/verification.json), and [analysis entry point](../examples/pod_ridge_late_htf_radial_diagnostic.py).

### Integrity and limits

The screen completed 48 neural fits in **28.8 minutes** of wall time. A separate verify-only audit rebuilt the leave-one-case-out POD targets, recomputed the pooled metrics, checked the baseline predictions and replayed all 48 neural checkpoints. The maximum replay difference was **3.41 × 10⁻¹³ K**, below the `1e-12` tolerance. Training-state, history, prediction and checkpoint hashes matched. No official test labels were loaded and no physical solver was run.

This is internal cross-validation on eight historical training cases. It is not independent confirmation, material or grid transfer, autonomous rollout, or a field-to-energy validation. The held-out cases have already been used by related historical development work and must not be described as an untouched test cohort.

### Evidence

- [Registered protocol, folds and model settings](../evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1/protocol.json)
- [Metrics, parameter-group and held-case scores](../evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1/summary.json)
- [Independent replay and integrity audit](../evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1/verification.json)
- [Compact FNO2D protocol, settings and fold assignments](../evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2/protocol.json)
- [Compact FNO2D metrics](../evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2/summary.json)
- [Compact FNO2D independent replay audit](../evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2/verification.json)
- [Compact FNO2D time, stage, cycle and radial error localization](../evidence/local_studies/pod_ridge_compact_fno_localization_20261201_r1/summary.json)
- [Localization integrity audit](../evidence/local_studies/pod_ridge_compact_fno_localization_20261201_r1/verification.json)
- [Training and verification entry point](../examples/pod_ridge_fno_residual_cv.py)
- [Compact FNO2D follow-up entry point](../examples/pod_ridge_compact_fno_residual_followup.py)
- [Saved-prediction error-localization entry point](../examples/pod_ridge_compact_fno_residual_localization.py)

## 中文

### 结果

在 POD/Ridge 上增加神经残差校正后，三个校正模型的汇总内部场误差都有改善，但都没有超过对应的直接场预测模型。FNO2D 校正没有优于 POD/Ridge：全场 RMSE 为 **1.705 ± 0.222 K**，POD/Ridge 单独使用为 **1.685 K**。FNO2D 校正优于匹配尺度后的独立 FNO2D 参考（**1.933 ± 0.229 K**），但仍略差于非神经基线。在 8 个留出工况中，FNO2D 有 **6 个**工况的误差高于 POD/Ridge，对 Parameter 1 尤其不稳定。

表现最好的残差校正器是稠密场 MLP，RMSE 为 **1.037 ± 0.003 K**；其次是 Fourier 特征算子 **1.054 ± 0.043 K** 和 DeepONet **1.136 ± 0.028 K**。三者均优于 POD/Ridge，但仍未超过各自的直接预测参考值 **0.840 ± 0.019 K**、**0.867 ± 0.021 K** 和 **1.014 ± 0.013 K**。因此，该混合结构作为探索性残差学习结果保留，不晋级任何模型或默认检查点。

### 模型与协议

基底模型采用 rank-16 POD 表示和 Ridge 回归（`alpha=1`），根据已观测入口场与 11 维归档条件预测温度场残差。11 维条件由 9 个控制量和 2 个阶段指示量组成。神经模型学习基底预测剩余的场误差，并通过时间门控确保局部时间零点的校正严格为零，因此所有模型都精确保留观测入口场。

评价使用 WP4 既有的四个外层工况分组折。每折使用 6 个完整工况训练（24 条场记录），留出 2 个完整工况验证（8 条场记录）；Parameter 1 与 Parameter 2 各有一个留出工况。为避免校正模型学习 POD 对训练样本的乐观拟合误差，外层 6 个训练工况分别使用“另外 5 个工况”拟合的 POD/Ridge 生成残差目标。验证预测中的 POD/Ridge 则仅在该折全部 6 个训练工况上拟合。

所有神经模型均使用 CPU float64、AdamW（`lr=1e-3`、权重衰减 `1e-5`）、梯度裁剪 `1.0`、三个种子（`20261121`、`20261122`、`20261123`），每次全批次更新 150 次。FNO2D 校正器宽度为 16，包含 6 个时间模态、10 个空间模态和 3 个频谱块，共 93,650 个可训练参数。稠密 MLP 为 `213 → 128 → 128 → 10,100`，共 1,346,804 个参数。DeepONet 为 85,696 个参数，Fourier 特征算子为 88,256 个参数。

### 折外结果

下表报告三个初始化种子汇总折外 RMSE 的均值 ± 样本标准差。标准差反映初始化差异，不代表工况总体的不确定性。POD/Ridge 为确定性模型，在相同外层折上计算一次。

| 预测器 | 可训练参数 | 全场 RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---:|---:|---:|---:|
| POD/Ridge 基底 | — | **1.685** | 1.712 | 1.657 |
| POD/Ridge + FNO2D 残差 | 93,650 | 1.705 ± 0.222 | 1.708 ± 0.108 | 1.694 ± 0.360 |
| POD/Ridge + 紧凑 FNO2D 残差 | 6,546 | 1.705 ± 0.063 | 1.816 ± 0.091 | 1.583 ± 0.101 |
| POD/Ridge + 稠密 MLP 残差 | 1,346,804 | **1.037 ± 0.003** | 1.088 ± 0.003 | **0.984 ± 0.005** |
| POD/Ridge + DeepONet 残差 | 85,696 | 1.136 ± 0.028 | 1.081 ± 0.038 | 1.188 ± 0.031 |
| POD/Ridge + Fourier 特征残差 | 88,256 | 1.054 ± 0.043 | **1.057 ± 0.060** | 1.050 ± 0.026 |

各预测器在 Parameter 1 / Parameter 2 上的全场 RMSE 为：

| 预测器 | Parameter 1 (K) | Parameter 2 (K) |
|---|---:|---:|
| POD/Ridge 基底 | 0.958 | 2.182 |
| POD/Ridge + FNO2D 残差 | 1.142 ± 0.106 | 2.123 ± 0.307 |
| POD/Ridge + 紧凑 FNO2D 残差 | 1.135 ± 0.136 | 2.124 ± 0.096 |
| POD/Ridge + 稠密 MLP 残差 | 0.745 ± 0.009 | 1.264 ± 0.002 |
| POD/Ridge + DeepONet 残差 | 0.749 ± 0.021 | 1.421 ± 0.041 |
| POD/Ridge + Fourier 特征残差 | 0.751 ± 0.021 | 1.287 ± 0.059 |

Parameter 1 和 Parameter 2 是两个归档参数组的报告用名称。该小规模样本不能建立材料因素的因果结论，也不能证明未见材料迁移。FNO2D 在 Parameter 1 上比 POD/Ridge 高 **19.3%**，在 Parameter 2 上低 **2.7%**。参数组之间的反向变化解释了其汇总结果为何未能改善。

### 紧凑 FNO2D 后续筛选

为检验参考校正器是否过大，第二轮将 FNO2D 从宽度 16、6 个时间模态、10 个空间模态和 3 个频谱块（**93,650 个参数**）缩小为宽度 8、4 个时间模态、6 个空间模态和 2 个频谱块（**6,546 个参数，减少 93.0%**）。该轮保持相同四折、交叉拟合 POD 目标、三个种子和每次拟合 150 次更新。紧凑模型全场 RMSE 为 **1.705 ± 0.063 K**，POD/Ridge 基底为 **1.685 K**。种子间波动更小，但平均误差没有降低。SMA RMSE 增至 **1.816 ± 0.091 K**，HTF RMSE 则降至 **1.583 ± 0.101 K**。在 8 个留出工况中的 6 个，紧凑模型的全场误差高于 POD/Ridge。因此，单纯减小模型规模没有解决残差校正效果不佳的问题；该分支仍作为探索性结果保留，不予晋级。

这次 12 拟合后续筛选耗时 **13.7 分钟**。独立回放检查了全部检查点并重新计算折外汇总指标，最大预测差值为 **3.41 × 10⁻¹³ K**。没有运行物理求解器，也没有读取正式测试标签。

对同一组折外预测进行的误差定位表明，通道误差变化依赖时间段。入口后的归一化时间 **0.0–0.2** 内，HTF RMSE 从 **3.07 降至 2.70 K**（−12.0%），SMA 从 **1.31 变为 1.29 K**（−1.5%）。后段 **0.6–1.0** 内，HTF RMSE 从 **0.54 升至 0.85 K**（+56.5%），SMA 从 **1.75 升至 1.94 K**（+11.0%）。HTF 后段增加出现在两个报告用参数组；Parameter 1 的 SMA 后段误差也由 **0.89 升至 1.43 K**。按归档阶段，HTF 校正改善了两个 Heat-rejection stage 循环块（−15.9% 和 −9.1%），但使两个 Cooling stage 块退步（+8.7% 和 +10.9%）。这些结果是同一 8 工况队列上的事后描述，不是独立验证。它们为下一步 WP4 提供了“后期、分阶段校正”的待验证假设；当前没有证据支持继续统一缩小模型规模。

### 冷却阶段后段径向诊断

只核验回放将 HTF 后段误差定位在冷却阶段径向节点 75–100。对 **Parameter 2**，归一化时间 0.6–1.0 的外侧带 RMSE 在第一循环为 POD/Ridge **1.490 K**，第二循环为 **1.503 K**。紧凑 FNO2D、后段加权 FNO2D 和折内学习门控在两个循环上的误差仍为 **1.836–2.053 K**：

| 预测器 | 第一循环 RMSE (K) | 第一循环校正方向 α | 第二循环 RMSE (K) | 第二循环校正方向 α |
|---|---:|---:|---:|---:|
| POD/Ridge | **1.490** | — | **1.503** | — |
| 紧凑 FNO2D 残差 | 2.053 | −0.517 | 1.870 | −0.570 |
| 后段加权 FNO2D 残差 | 1.985 | −0.592 | 1.858 | −0.542 |
| 折内学习门控 | 2.000 | −0.548 | 1.836 | −0.598 |

每个分数汇总既有四折、8 工况折外预测和三个神经网络种子。方向统计量是校正量在“抵消 POD/Ridge 残差”的方向上的投影除以校正能量；负数表示校正包含与基线误差同向的分量。三个残差方案在该区域平均均会增大误差；后段加权和学习门控都未修复这一点。这仍是已分析队列上的描述性结果，并非独立测试。该区域继续以 POD/Ridge 作为参考，不晋级神经校正；若后续增加分区门控，必须采用独立且无折间泄漏的选择协议。

该定位从保存预测重新计算 **36** 条组别—循环—径向指标，没有新增训练、求解器调用或正式测试标签访问。详见[协议](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/protocol.json)、[汇总](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/summary.json)、[核验](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/verification.json)及[分析脚本](../examples/pod_ridge_late_htf_radial_diagnostic.py)。

### 完整性与边界

本次完成 48 次神经拟合，墙钟时间为 **28.8 分钟**。随后进行独立只核验：重建逐工况留出的 POD 残差目标，重新计算汇总指标，复算基线预测，并回放全部 48 个神经检查点。最大回放差值为 **3.41 × 10⁻¹³ K**，低于 `1e-12` 容差。训练状态、训练历史、预测和检查点哈希均匹配。没有加载正式测试标签，也没有运行物理求解器。

该结果是 8 个历史训练工况上的内部交叉验证，不构成独立确认、材料或网格迁移、自主多循环预测，也不是场到能量验证。相关历史开发工作已经使用过这些留出工况，因此不能将其称为未触碰测试集。

### 证据

- [协议、折分配和模型设置](../evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1/protocol.json)
- [指标、参数组及逐工况结果](../evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1/summary.json)
- [独立回放与完整性核验](../evidence/local_studies/pod_ridge_fno_residual_cv_20261201_r1/verification.json)
- [紧凑 FNO2D 协议、设置和折分配](../evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2/protocol.json)
- [紧凑 FNO2D 指标](../evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2/summary.json)
- [紧凑 FNO2D 独立回放核验](../evidence/local_studies/pod_ridge_compact_fno_residual_20261201_r2/verification.json)
- [紧凑 FNO2D 时间、阶段、循环及径向误差定位](../evidence/local_studies/pod_ridge_compact_fno_localization_20261201_r1/summary.json)
- [误差定位完整性核验](../evidence/local_studies/pod_ridge_compact_fno_localization_20261201_r1/verification.json)
- [训练和核验入口](../examples/pod_ridge_fno_residual_cv.py)
- [紧凑 FNO2D 后续筛选入口](../examples/pod_ridge_compact_fno_residual_followup.py)
- [基于存档预测的误差定位入口](../examples/pod_ridge_compact_fno_residual_localization.py)
