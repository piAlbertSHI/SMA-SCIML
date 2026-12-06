# HRO Parameter Readout Audit

## English

### Naming and scope

This report labels the two categorical groups in the compatible archive **Parameter 1** and **Parameter 2**. These are group identifiers, not scalar parameter values. Continuous geometry and operating controls remain separate model inputs.

Use **Parameter 1**, **Parameter 2**, and, only when supported by new independent data, **Parameter 3**, **Parameter 4**, and so on. Keep the archived identifiers inside code and audit metadata; do not use them as report or figure labels.

### Readout architectures and evidence

| Readout | Training and validation | Result | Decision |
|---|---|---|---|
| Parameter-conditioned cooling stage SMA residual heads | Three seeds; 120 updates per branch; state and transition backbone frozen; internal validation | Both parameter-specific heads improved the late-SMA proxy for every seed. The shared state and both group-specific SMA heads were exactly preserved in the merged readout. | Passed the registered internal screen; remains a local candidate. |
| Parameter-conditioned cooling stage HTF time-gated heads | Three seeds; 120 updates; only the cooling stage HTF residual decoder head trained; `t²` gate and 0.25 residual scale | Parameter 1 passed its internal screen. Parameter 2 did not improve late HTF consistently; the combined routed candidate failed. | No promotion. |
| HTF adapter leave-one-condition-out audit | Five condition folds per group; four fit conditions and one held-out condition per fold; three seeds per fold | Parameter 1: late HTF RMSE −2.73%, 3/5 improved folds. Parameter 2: −23.15%, 4/5 improved folds. | Overall gate failed. The worst held-out late-HTF regressions were +81.9% and +116.3%, one in each group. |
| Selected routed HTF head on historical Cycle 3 · Cooling stage | One historical three-cycle case per group; three seeds; post-selection diagnostic | Future HTF RMSE changed from 0.6112 to 0.5755 K for Parameter 1 (−5.85%) and 1.0714 to 1.0087 K for Parameter 2 (−5.86%). Protected fields were invariant to numerical precision. | Descriptive only. These cases had already been opened, and the independent condition-level gate failed. |
| Joint parameter-conditioned SMA readout on historical Cycle 3 · Cooling stage | One historical three-cycle case per group; three seeds; post-selection diagnostic | SMA RMSE changed from 1.5318 to 1.4967 K for Parameter 1 (−2.29%) and 1.7405 to 1.6386 K for Parameter 2 (−5.86%). HTF RMSE was exactly unchanged. | Descriptive only; no default-model promotion. |

For the leave-one-condition-out adapter audit, the fold is the held-out **condition**, not an individual seed. Three seed results are pooled within each condition before counting folds; at least two of three seeds must improve within each passing fold. The overall gate requires at least four improved late-HTF and future-HTF condition folds in each Parameter group, non-regressive future-field scores, and exact preservation of the registered state, SMA, entry, and protected HTF outputs. The corrected audit replayed all 30 saved branches and found no new training or solver calls.

### Cooling stage SMA readout: held-out condition evaluation

The next study trained a zero-initialized, two-expert residual decoder for the cycle-2, cooling stage SMA field. The selected expert was routed by the **Parameter 1** or **Parameter 2** label; the state backbone and other field outputs stayed frozen. Each leave-one-condition-out fold fit four conditions and held one out, with three seeds and 120 AdamW updates per branch (learning rate `3e-4`, weight decay `1e-4`, gradient clipping `1.0`). The residual scale was `0.1`; late-time SMA supervision was combined with source-model distillation before normalized time `0.60` at weight `0.5`. The ten archived two-cycle conditions were used; there was no fresh backbone training or physical solver call. Total wall time was 36.5 minutes.

| Parameter group | Cycle 2 late SMA RMSE, reference → candidate | Pooled change | Late-SMA folds improved / seed-stable | Cycle 1 full SMA | Cycle 2 full SMA | Cycle 2 full field | Group gate |
|---|---:|---:|---:|---:|---:|---:|---|
| Parameter 1 | 0.8244 → 0.6693 K | −18.82% | 3/5 · 3/5 | +0.13% · 2/5 non-regressive | −15.02% · 3/5 | −10.51% · 3/5 | Fail |
| Parameter 2 | 1.5576 → 1.1930 K | −23.41% | 4/5 · 4/5 | −3.71% · 4/5 non-regressive | −11.71% · 4/5 | −6.12% · 4/5 | Pass |

The changes compare candidate and reference RMSE; negative values indicate lower error. Fold counts pool the three seed-level RMSE values within each held-out condition. The overall two-set gate failed because Parameter 1 missed the four-of-five fold and seed-stability thresholds, and its first-cycle SMA and full-field scores were non-regressive in only two and three folds, respectively. Parameter 2 passed its registered group gate, but that does not promote the joint readout.

The largest regressions localize to three held-out conditions:

| Parameter group / fold | Radius | Wall thickness | Peak pressure | Flush-volume target ratio | Cycle 2 late SMA | Cycle 2 full SMA | Cycle 1 full SMA | Cycle 2 full field | Late-SMA seeds improved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parameter 1 / 4 | 32 mm | 160 µm | 0.882 MPa | 0.961 | +58.9% | +26.0% | +46.0% | +14.1% | 0/3 |
| Parameter 1 / 5 | 40 mm | 200 µm | 0.897 MPa | 0.971 | +21.9% | +5.0% | +47.0% | +1.9% | 0/3 |
| Parameter 2 / 1 | 40 mm | 200 µm | 1.526 MPa | 1.171 | +67.1% | +48.2% | +52.8% | +34.8% | 0/3 |

![Held-out SMA error changes for Parameter 1 and Parameter 2 by condition](../assets/research_v1/hro_parameter_sma_condition_cv_20261201_parameter_labels.png)

Parameter 1 fold 4 is the smallest radius/thickness condition within that set. Parameter 2 fold 1 has the largest flush-volume target ratio within its set. The controls vary together across only five conditions per set, so these are failure locations, not evidence that any one control caused the regression. All 30 saved branches were replayed; the maximum difference in protected outputs was `1.14e-13`, below the `1e-12` tolerance. No default HRO weights were changed.

### Spatial diagnosis of the three SMA regressions

The saved three-seed pointwise RMS maps localize the regressions differently. For Parameter 1, folds 4 and 5 have their largest late-time increases in the outer-radius band (`r/R ≥ 0.80`): the mean candidate-minus-reference error changes are `+0.809 K` and `+0.748 K` in cycle 1, with `99.8%` and `100%` of outer-band late-time cells worse. Fold 5 also shows broad outer-radius degradation before normalized time `0.60` (`+0.273 K` on average; `96.0%` of cells worse), so its error is not confined to the late interval. Parameter 1 fold 4 has a smaller, more localized early/mid improvement near the center, which does not offset its late and outer-radius regression.

Parameter 2 fold 1 is more broadly affected. During cycle 1 after normalized time `0.60`, mean error increases are `+1.139 K` at the center, `+0.362 K` in the middle band and `+1.974 K` at the outer radius; all outer-band cells are worse. The same outer-radius pattern persists in cycle 2 (`+1.978 K`, with `100%` of late-time cells worse), alongside positive changes in the center and middle bands. Thus this fold reflects a broad two-cycle mismatch with a strong outer-radius component, rather than a late-only local failure.

The corrected figure below is rendered from the saved profiles without additional model inference. It uses output slots 1 and 3 for cycles 1 and 2, respectively. The original `failure_maps.png` is retained unchanged for audit traceability, but its cycle-panel indexing was wrong; use `failure_maps_corrected.png` for interpretation. The repair record binds the old and corrected image hashes, both plotting-script hashes, and the slot mapping. These maps are descriptive post-CV diagnostics on already inspected folds, not independent validation or a causal attribution. Geometry and operating controls co-vary in this small cohort.

![Corrected spatial diagnosis of held-out SMA regressions](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/failure_maps_corrected.png)

Evidence: [diagnostic summary](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/summary.json), [render repair record](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/render_repair.json), and [corrected plotting script](../examples/plot_hro_parameter_sma_failure_maps_corrected.py). The pointwise profile array is retained in the local research archive and is not part of this curated distribution.

### Fold-local input-support diagnostic

To check whether the three failed late-SMA folds simply lie far from their fitting data, a verify-only audit measured each held-out condition's nearest-neighbor distance among the four fitting conditions in its own Parameter Set. The four controls were standardized using only that fold's fitting conditions. The same existing ten-condition CV labels and metrics were reused; no model was trained, no three-cycle condition was opened, and no physical solver was run.

| Parameter Set / fold | Nearest distance (within-group rank) | Controls outside training ranges | Late cycle-2 SMA RMSE change | Improved seeds |
|---|---:|---|---:|---:|
| Parameter 1 / 1 | 1.376 (4/5) | radius, wall thickness, peak pressure | −44.2% | 3/3 |
| Parameter 1 / 2 | 2.245 (3/5) | flush-volume ratio | −29.0% | 3/3 |
| Parameter 1 / 3 | 2.916 (2/5) | peak pressure | −41.6% | 3/3 |
| Parameter 1 / 4 | **3.275 (1/5)** | radius, wall thickness, flush-volume ratio | **+58.9%** | 0/3 |
| Parameter 1 / 5 | 1.158 (5/5) | None | **+21.9%** | 0/3 |
| Parameter 2 / 1 | **5.245 (1/5)** | flush-volume ratio | **+67.1%** | 0/3 |
| Parameter 2 / 2 | 1.520 (5/5) | peak pressure, flush-volume ratio | −42.2% | 3/3 |
| Parameter 2 / 3 | 1.877 (3/5) | radius, wall thickness | −50.8% | 3/3 |
| Parameter 2 / 4 | 2.176 (2/5) | radius, wall thickness, peak pressure | −46.7% | 3/3 |
| Parameter 2 / 5 | 1.683 (4/5) | None | −55.1% | 3/3 |

The nearest-distance score ranks conditions **within** each Parameter Set; its scale is estimated separately in every fold. Two of the three regressions are the farthest conditions in their group, but Parameter 1 fold 3 is also the second-farthest and improves in every seed. More importantly, Parameter 1 fold 5 regresses while having the shortest nearest-neighbor distance and staying inside all four individual training ranges. Input distance therefore identifies some sparse-support failures but cannot explain all regressions or serve as a stand-alone prediction-rejection rule. With five conditions per group and correlated controls, this is a diagnostic only; it does not calibrate uncertainty or establish the cause of failure.

Keep the current model decision unchanged and avoid another parameter sweep on these same folds. A support-aware rejection rule would need independent calibration conditions and a frozen coverage-risk evaluation. The [protocol, complete distances and source hashes](../evidence/local_studies/hro_parameter_sma_support_distance_20261201_r1/summary.json), [verification](../evidence/local_studies/hro_parameter_sma_support_distance_20261201_r1/verification.json), and [analysis script](../examples/audit_hro_parameter_sma_support_distance.py) preserve this audit.

### Can the model support more parameter groups?

The compatible archived expansion contains **10 two-cycle conditions** (five for each of Parameter 1 and Parameter 2) and **two three-cycle conditions** (one for each). The physics fingerprint, state contract and field grid match the current HRO; condition IDs are disjoint from current HRO cases. The condition-level cross-validation did not use the three-cycle cases, although separate post-selection audits have since examined those same historical cases, so they are no longer independent test data. The legacy raw MAT files are not locally available, although the source request sidecars and archive manifest were checked. The derived export pipeline also differs from the current HRO pipeline. The ten two-cycle conditions vary geometry and operating controls within the same two groups; those continuous variations do not constitute a new categorical group. The archive therefore supports Parameter 1 and Parameter 2, but not an independent Parameter 3.

The current-data-only boundary record [material_generalization_boundary_20261203_r1/summary.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/summary.json) independently reconciles this conclusion with the 63-case single-cycle index: the current cohort contains 56 Parameter 1 and 7 Parameter 2 cases, and its test split contains Parameter 1 only. The replay verification is [verification.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/verification.json). No new fit or solver call was used.

The inference wrapper in [`parameter_routed_hro.py`](../SciML/models/v13/parameter_routed_hro.py) accepts an explicit label-to-feature/checkpoint mapping. The current learned material context has two dimensions: Parameter 1 is encoded as `[1, 0]` and Parameter 2 as `[0, 1]`. The registered training screen defines exactly these two groups. Adding a label alone would not create a trained or physically meaningful Parameter 3. A valid extension needs additional compatible conditions plus an updated material-conditioning and training protocol. For more than two documented parameter configurations, a scalable design should condition on measured continuous constitutive parameters and keep the **Parameter N** label as metadata; transfer would still require a held-out parameter-group evaluation. No new group should be created by splitting or renaming existing conditions.

Further tuning on these same five-condition folds would convert them into development data and would not provide new generalization evidence. Keep the current default HRO unchanged, retain the SMA readout as an unpromoted local candidate, and resume expansion when independent conditions for another parameter set are available. No physical simulations or GitHub updates were made in this audit.

### Evidence

- [Corrected condition-level HTF cross-validation report](HRO_PARAMETER_EXPANSION_CV_20261201.md)
- [Condition-level cross-validation replay](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/summary.json)
- [Parameter-conditioned HTF screen](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/summary.json)
- [Selected routed HTF post-selection diagnostic](../evidence/local_studies/hro_parameter_routed_three_cycle_postselection_20261130_r1/summary.json)
- [Parameter-conditioned SMA readout screen](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)
- [SMA held-out condition study and replay evidence](../evidence/local_studies/hro_parameter_sma_condition_cv_20261201_r1/summary.json)
- [SMA condition CV figure source](../examples/plot_hro_parameter_sma_condition_cv.py)
- [Historical Cycle 3 · Cooling stage SMA readout replay](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)
- [Archived cohort compatibility audit](../evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/audit.json)

## 中文

### 命名与范围

本报告将兼容归档中的两个类别组直接称为 **Parameter 1** 和 **Parameter 2**。这是组别标识，不是两个标量参数值。连续的几何和运行控制仍作为独立模型输入。

后续新增组仅在获得独立数据支持后按顺序命名为 **Parameter 3**、**Parameter 4** 等。归档内部标识保留在代码和审计元数据中，不作为报告或图表标签。

### 读出结构与证据

| 读出方案 | 训练和验证 | 结果 | 判断 |
|---|---|---|---|
| 参数条件冷却阶段 SMA 残差读出头 | 三种子；每分支 120 次更新；冻结状态和转移骨干；内部验证 | 两个参数组的专属读出头均在每个种子上改善 SMA 后段代理指标；合并读出中的共享状态和两个参数组专属 SMA 头均精确保留。 | 通过预设内部筛选，仍是本地候选。 |
| 参数条件冷却阶段 HTF 时间门读出头 | 三种子；120 次更新；只训练冷却阶段 HTF 残差解码头；时间门为 `t²`，残差尺度为 0.25 | Parameter 1 通过内部筛选；Parameter 2 的后段 HTF 未能稳定改善；合并路由候选未通过。 | 不晋级。 |
| HTF 适配器留一工况交叉验证 | 每组 5 个工况折；每折 4 个拟合工况、1 个留出工况；每折三个种子 | Parameter 1：后段 HTF RMSE 降低 2.73%，5 折中改善 3 折。Parameter 2：降低 23.15%，改善 4/5 折。 | 总门槛未通过。每组各有一个严重留出退步，后段 HTF 分别增加 81.9% 和 116.3%。 |
| 已选 HTF 路由头在历史 Cycle 3 · Cooling stage 上的回放 | 每组一个历史三循环工况；三个种子；选择后的诊断 | Parameter 1 future HTF RMSE 从 0.6112 降至 0.5755 K（5.85%）；Parameter 2 从 1.0714 降至 1.0087 K（5.86%）。受保护场在数值精度内保持不变。 | 仅作描述性结果。两个工况此前已打开，独立的按工况门槛未通过。 |
| 联合参数条件 SMA 读出头在历史 Cycle 3 · Cooling stage 上的回放 | 每组一个历史三循环工况；三个种子；选择后的诊断 | Parameter 1 SMA RMSE 从 1.5318 降至 1.4967 K（2.29%）；Parameter 2 从 1.7405 降至 1.6386 K（5.86%）。HTF RMSE 精确不变。 | 仅作描述性结果，不替换默认模型。 |

HTF 留一工况审计中的一折指一个留出**工况**，不是单个随机种子。每个工况先汇总三个种子的结果再统计折数；每个通过的工况折至少要有三个种子中的两个改善。总门槛要求每个 Parameter 组的后段 HTF 和 future HTF 至少各有四个工况折改善、future 场不退步，并精确保留登记的状态、SMA、入口和受保护 HTF 输出。修正后的审计重放了全部 30 个保存分支，没有新增训练或物理求解调用。

### 冷却阶段 SMA 读出头：留出工况评估

后续研究训练了一个零初始化的双专家残差解码头，用于第二循环冷却阶段的 SMA 场。模型按 **Parameter 1** 或 **Parameter 2** 标签路由到对应专家；状态骨干和其他温度场输出保持冻结。每个留一工况折使用 4 个工况拟合、1 个工况留出，每个分支使用 3 个种子和 120 次 AdamW 更新（学习率 `3e-4`、权重衰减 `1e-4`、梯度裁剪阈值 `1.0`）。残差尺度为 `0.1`；归一化时间 `0.60` 之前加入权重为 `0.5` 的源模型蒸馏项，后段加强 SMA 监督。本研究仅使用归档中的 10 个两循环工况，没有重新训练骨干，也没有调用物理求解器；总运行时间为 36.5 分钟。

| 参数组 | 第二循环后段 SMA RMSE，参考 → 候选 | 汇总变化 | 后段 SMA 改善折 / 种子稳定折 | 第一循环全段 SMA | 第二循环全段 SMA | 第二循环全场 | 组内门槛 |
|---|---:|---:|---:|---:|---:|---:|---|
| Parameter 1 | 0.8244 → 0.6693 K | −18.82% | 3/5 · 3/5 | +0.13% · 2/5 未退步 | −15.02% · 3/5 | −10.51% · 3/5 | 未通过 |
| Parameter 2 | 1.5576 → 1.1930 K | −23.41% | 4/5 · 4/5 | −3.71% · 4/5 未退步 | −11.71% · 4/5 | −6.12% · 4/5 | 通过 |

变化量为候选相对参考模型的 RMSE 变化，负数表示误差降低。统计工况折时，先在每个留出工况内汇总三个种子的 RMSE。双参数集总门槛未通过：Parameter 1 的后段 SMA 改善折数和种子稳定折数均未达到至少 4/5；其第一循环 SMA 和全场不退步的工况折也分别只有 2/5 和 3/5。Parameter 2 通过了组内门槛，但这不代表联合读出头可以晋级。

最大退步集中在以下三个留出工况：

| 参数组 / 折 | 半径 | 壁厚 | 峰值压力 | 目标冲洗体积比 | 第二循环后段 SMA | 第二循环全段 SMA | 第一循环全段 SMA | 第二循环全场 | 后段 SMA 改善种子 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Parameter 1 / 4 | 32 mm | 160 µm | 0.882 MPa | 0.961 | +58.9% | +26.0% | +46.0% | +14.1% | 0/3 |
| Parameter 1 / 5 | 40 mm | 200 µm | 0.897 MPa | 0.971 | +21.9% | +5.0% | +47.0% | +1.9% | 0/3 |
| Parameter 2 / 1 | 40 mm | 200 µm | 1.526 MPa | 1.171 | +67.1% | +48.2% | +52.8% | +34.8% | 0/3 |

![Parameter 1 和 Parameter 2 各留出工况的 SMA 误差变化](../assets/research_v1/hro_parameter_sma_condition_cv_20261201_parameter_labels.png)

Parameter 1 第 4 折是该组半径和壁厚最小的工况；Parameter 2 第 1 折的目标冲洗体积比是该组最大值。每组仅有 5 个工况，且几何、压力与冲洗比共同变化，因此这些结果定位了退步工况，但不能据此认定某个单独控制量是原因。全部 30 个已保存分支均完成回放；受保护输出最大差值为 `1.14e-13`，低于 `1e-12` 容差。默认 HRO 权重没有改动。

### 三个 SMA 退步工况的时空定位

由保存的三种子逐点 RMS 图可见，Parameter 1 与 Parameter 2 的退步分布不同。Parameter 1 第 4、5 折在外侧半径带（`r/R ≥ 0.80`）的后段恶化最明显：第一循环候选相对参考的平均误差分别增加 `0.809 K` 和 `0.748 K`，该区域后段分别有 `99.8%` 和 `100%` 的时空格点误差变大。第 5 折在归一化时间 `0.60` 之前也有较广的外侧恶化（平均增加 `0.273 K`，`96.0%` 的格点变差），所以其退步并非只发生在后段。Parameter 1 第 4 折中心附近的早中段改善较小且局部，不能抵消后段和外侧区域的恶化。

Parameter 2 第 1 折的影响范围更广。第一循环归一化时间 `0.60` 之后，中心、中间带和外侧半径的平均误差分别增加 `1.139 K`、`0.362 K` 和 `1.974 K`；外侧后段所有格点均变差。第二循环仍出现相同外侧模式（平均增加 `1.978 K`，后段 `100%` 的格点变差），同时中心和中间带也为正向误差变化。因此该折表现为跨两个循环的广泛失配，并伴随显著外侧恶化，而非只在后段局部失效。

下图由已保存的误差剖面直接绘制，没有重新推理模型。循环 1 和循环 2 分别取输出槽位 1 与 3。原始 `failure_maps.png` 保留用于审计追溯，但其循环面板索引有误；解读时应使用 `failure_maps_corrected.png`。修复记录绑定原图和修正图哈希、两份绘图脚本哈希及槽位映射。这些图仅用于描述已经检查过的交叉验证留出折，不构成独立验证，也不能用于因果归因；小样本中几何与运行控制共同变化。

![修正后的 SMA 留出退步时空定位](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/failure_maps_corrected.png)

证据：[诊断汇总](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/summary.json)、[绘图修复记录](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/render_repair.json)和[修正绘图脚本](../examples/plot_hro_parameter_sma_failure_maps_corrected.py)。逐点误差剖面数组保留在本地研究归档中，不属于此精选分发包。

### 折内输入支持度诊断

为检查三个后段 SMA 退步折是否只是远离拟合数据，本次只核验审计计算了每个留出工况到同一 Parameter 组四个拟合工况的最近邻距离。四个控制量仅使用该折的拟合工况均值和标准差进行标准化。分析复用了已有十工况交叉验证标签与指标；没有训练模型、打开三循环工况或调用物理求解器。

| 参数组 / 折 | 最近邻距离（组内排名） | 超出拟合工况范围的控制量 | 第二循环后段 SMA RMSE 变化 | 改善种子 |
|---|---:|---|---:|---:|
| Parameter 1 / 1 | 1.376（4/5） | 半径、壁厚、峰值压力 | −44.2% | 3/3 |
| Parameter 1 / 2 | 2.245（3/5） | 目标冲洗体积比 | −29.0% | 3/3 |
| Parameter 1 / 3 | 2.916（2/5） | 峰值压力 | −41.6% | 3/3 |
| Parameter 1 / 4 | **3.275（1/5）** | 半径、壁厚、目标冲洗体积比 | **+58.9%** | 0/3 |
| Parameter 1 / 5 | 1.158（5/5） | 无 | **+21.9%** | 0/3 |
| Parameter 2 / 1 | **5.245（1/5）** | 目标冲洗体积比 | **+67.1%** | 0/3 |
| Parameter 2 / 2 | 1.520（5/5） | 峰值压力、目标冲洗体积比 | −42.2% | 3/3 |
| Parameter 2 / 3 | 1.877（3/5） | 半径、壁厚 | −50.8% | 3/3 |
| Parameter 2 / 4 | 2.176（2/5） | 半径、壁厚、峰值压力 | −46.7% | 3/3 |
| Parameter 2 / 5 | 1.683（4/5） | 无 | −55.1% | 3/3 |

最近邻距离只在各 Parameter 组内排序，因为每折分别估计其标准化尺度。三个退步折中有两个是组内距离最远的工况，但 Parameter 1 第 3 折同样是距离第二远的工况，却在全部种子上改善。更关键的是，Parameter 1 第 5 折虽然最近邻距离最小、四个控制量均处于训练范围内，仍然退步。因此输入距离能标出部分稀疏支持域的失败，却不能解释所有退步，也不能单独作为预测拒绝规则。每组仅有五个工况且控制量相关，这只能作为诊断；不能据此校准不确定性或确认退步原因。

模型决策保持不变，不再针对相同折做参数扫描。若建立支持域拒绝规则，需要独立校准工况，并预先冻结覆盖率—风险评价。[协议、完整距离与源哈希](../evidence/local_studies/hro_parameter_sma_support_distance_20261201_r1/summary.json)、[核验记录](../evidence/local_studies/hro_parameter_sma_support_distance_20261201_r1/verification.json)和[分析脚本](../examples/audit_hro_parameter_sma_support_distance.py)保留此次审计。

### 是否可以扩展到更多参数组？

兼容归档扩展包含 **10 个两循环工况**（Parameter 1 和 Parameter 2 各 5 个）和 **2 个三循环工况**（各 1 个）。物理指纹、状态契约和场网格与当前 HRO 匹配，工况 ID 与当前 HRO 工况不重叠。按工况交叉验证没有使用三循环工况，但项目中另有选择后的审计已检查过这些历史工况，因此它们不再是独立测试数据。旧索引中的原始 MAT 文件本地不可用，但已核对源请求旁文件和归档清单；派生数据的导出流程也与当前 HRO 流程不同。这 10 个两循环工况是在相同两个组内改变几何和运行控制；连续变量变化不能构成新的类别组。因此现有归档支持 Parameter 1 和 Parameter 2，不能提供独立的 Parameter 3。

当前数据边界记录 [material_generalization_boundary_20261203_r1/summary.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/summary.json) 将这一结论与 63 工况单循环索引重新核对：当前队列包含 56 个 Parameter 1 和 7 个 Parameter 2，测试划分仅有 Parameter 1。回放核验见 [verification.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/verification.json)。本次没有新增拟合或求解器调用。

推理包装器 [`parameter_routed_hro.py`](../SciML/models/v13/parameter_routed_hro.py) 接受显式的“标签—特征/检查点”映射。当前材料条件向量维度为 2：Parameter 1 编码为 `[1, 0]`，Parameter 2 编码为 `[0, 1]`；登记的训练筛选也只定义了这两组。只增加一个标签不会自动产生已训练或有物理意义的 Parameter 3。有效扩展需要新增兼容工况，并同步更新材料条件编码和训练协议。若获得独立且兼容的新组，按顺序命名为 **Parameter 3**、**Parameter 4** 等；不能通过拆分或重命名现有工况凑出新组。扩展到更多参数配置时，建议模型读取有记录依据的连续本构参数，并将 **Parameter N** 作为组别元数据；声称迁移能力前仍需用留出的参数组验证。

若继续针对相同的每组五个工况折调参，这些折就会转为开发数据，不能产生新的泛化证据。当前默认 HRO 保持不变；SMA 读出头保留为未晋级的本地候选。取得另一参数集的独立兼容工况后再继续扩展。本次审计没有运行物理仿真，也没有更新 GitHub。

### 证据

- [按工况修正后的 HTF 交叉验证报告](HRO_PARAMETER_EXPANSION_CV_20261201.md)
- [交叉验证重放结果](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/summary.json)
- [参数条件 HTF 筛选](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/summary.json)
- [HTF 路由头选择后诊断](../evidence/local_studies/hro_parameter_routed_three_cycle_postselection_20261130_r1/summary.json)
- [参数条件 SMA 读出筛选](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)
- [SMA 留出工况训练与回放证据](../evidence/local_studies/hro_parameter_sma_condition_cv_20261201_r1/summary.json)
- [SMA 留出工况图表脚本](../examples/plot_hro_parameter_sma_condition_cv.py)
- [历史 Cycle 3 · Cooling stage SMA 读出回放](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)
- [归档工况兼容性审计](../evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/audit.json)
