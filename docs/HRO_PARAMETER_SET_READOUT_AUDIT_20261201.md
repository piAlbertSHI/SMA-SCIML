# HRO Parameter-Set Readout Audit

## English

### Naming and scope

This report uses **Material Parameter Set 1** and **Material Parameter Set 2** on first mention, and **Parameter 1** / **Parameter 2** in tables and figures. They are the two categorical groups present in the compatible archive. Continuous geometry and operating controls remain model inputs; the group labels do not replace those variables.

The preferred future naming rule is **Parameter Set 1, Parameter Set 2, ...** in prose and **Parameter 1, Parameter 2, ...** in figure legends. This keeps the display readable while making clear that each label denotes a parameter set rather than one scalar coefficient.

### Readout architectures and evidence

| Readout | Training and validation | Result | Decision |
|---|---|---|---|
| Parameter-conditioned stage-4 SMA residual heads | Three seeds; 120 updates per branch; state and transition backbone frozen; internal validation | Both parameter-specific heads improved the late-SMA proxy for every seed. The shared state and both group-specific SMA heads were exactly preserved in the merged readout. | Passed the registered internal screen; remains a local candidate. |
| Parameter-conditioned stage-4 HTF time-gated heads | Three seeds; 120 updates; only the stage-4 HTF residual decoder head trained; `t²` gate and 0.25 residual scale | Parameter 1 passed its internal screen. Parameter 2 did not improve late HTF consistently; the combined routed candidate failed. | No promotion. |
| HTF adapter leave-one-condition-out audit | Five condition folds per group; four fit conditions and one held-out condition per fold; three seeds per fold | Parameter 1: late HTF RMSE −2.73%, 3/5 improved folds. Parameter 2: −23.15%, 4/5 improved folds. | Overall gate failed. The worst held-out late-HTF regressions were +81.9% and +116.3%, one in each group. |
| Selected routed HTF head on historical c3s4 | One historical three-cycle case per group; three seeds; post-selection diagnostic | Future HTF RMSE changed from 0.6112 to 0.5755 K for Parameter 1 (−5.85%) and 1.0714 to 1.0087 K for Parameter 2 (−5.86%). Protected fields were invariant to numerical precision. | Descriptive only. These cases had already been opened, and the independent condition-level gate failed. |
| Joint parameter-conditioned SMA readout on historical c3s4 | One historical three-cycle case per group; three seeds; post-selection diagnostic | SMA RMSE changed from 1.5318 to 1.4967 K for Parameter 1 (−2.29%) and 1.7405 to 1.6386 K for Parameter 2 (−5.86%). HTF RMSE was exactly unchanged. | Descriptive only; no default-model promotion. |

For the leave-one-condition-out adapter audit, the fold is the held-out **condition**, not an individual seed. Three seed results are pooled within each condition before counting folds; at least two of three seeds must improve within each passing fold. The overall gate requires at least four improved late-HTF and future-HTF condition folds in each Parameter group, non-regressive future-field scores, and exact preservation of the registered state, SMA, entry, and protected HTF outputs. The corrected audit replayed all 30 saved branches and found no new training or solver calls.

### Can the model add more parameter sets?

The compatible archived expansion contains **10 two-cycle conditions** (five per Parameter group) and **two three-cycle conditions** (one per group). The physics fingerprint, state contract and field grid match the current HRO; condition IDs are disjoint from current HRO cases. The condition-level cross-validation did not use the three-cycle cases, although separate post-selection audits have since examined those same historical cases, so they are no longer independent test data. The legacy raw MAT files are not locally available, although the source request sidecars and archive manifest were checked. The derived export pipeline also differs from the current HRO pipeline. The archive therefore supports two current groups, not a third independent group.

The inference wrapper in [`parameter_routed_hro.py`](../SciML/models/v13/parameter_routed_hro.py) accepts an explicit label-to-feature/checkpoint mapping. The current learned material context is two-dimensional (the present protocol encodes the two groups as `[1, 0]` and `[0, 1]`), and the registered training screen defines exactly those two groups. Adding a label alone would not create a trained or physically meaningful third condition. A valid extension needs additional compatible conditions plus an updated material-conditioning and training protocol. For a larger study, the preferred architecture is to condition on documented continuous constitutive parameters and keep the set label as metadata; this would still require held-out parameter-set validation before claiming transfer.

Further tuning on these same five-condition folds would convert them into development data and would not provide new generalization evidence. Keep the current default HRO unchanged, retain the SMA readout as an unpromoted local candidate, and resume expansion when independent conditions for another parameter set are available. No physical simulations or GitHub updates were made in this audit.

### Evidence

- [Corrected condition-level HTF cross-validation report](HRO_PARAMETER_EXPANSION_CV_20261201.md)
- [Condition-level cross-validation replay](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/summary.json)
- [Parameter-conditioned HTF screen](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/summary.json)
- [Selected routed HTF post-selection diagnostic](../evidence/local_studies/hro_parameter_routed_three_cycle_postselection_20261130_r1/summary.json)
- [Parameter-conditioned SMA readout screen](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)
- [Historical c3s4 SMA readout replay](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)
- [Archived cohort compatibility audit](../evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/audit.json)

## 中文

### 命名与范围

正文首次出现时使用 **Material Parameter Set 1** 和 **Material Parameter Set 2**，表格和图例中简写为 **Parameter 1** 与 **Parameter 2**。它们表示兼容归档中的两个类别组。连续的几何和运行控制仍是模型输入；组标签不替代这些变量。

建议后续统一采用：正文写 **Parameter Set 1、Parameter Set 2……**，图例写 **Parameter 1、Parameter 2……**。这样图表保持简洁，同时明确每个标签表示一个参数集，而不是单个标量系数。

### 读出结构与证据

| 读出方案 | 训练和验证 | 结果 | 判断 |
|---|---|---|---|
| 参数条件阶段 4 SMA 残差读出头 | 三种子；每分支 120 次更新；冻结状态和转移骨干；内部验证 | 两个参数组的专属读出头均在每个种子上改善 SMA 后段代理指标；合并读出中的共享状态和两个参数组专属 SMA 头均精确保留。 | 通过预设内部筛选，仍是本地候选。 |
| 参数条件阶段 4 HTF 时间门读出头 | 三种子；120 次更新；只训练阶段 4 HTF 残差解码头；时间门为 `t²`，残差尺度为 0.25 | Parameter 1 通过内部筛选；Parameter 2 的后段 HTF 未能稳定改善；合并路由候选未通过。 | 不晋级。 |
| HTF 适配器留一工况交叉验证 | 每组 5 个工况折；每折 4 个拟合工况、1 个留出工况；每折三个种子 | Parameter 1：后段 HTF RMSE 降低 2.73%，5 折中改善 3 折。Parameter 2：降低 23.15%，改善 4/5 折。 | 总门槛未通过。每组各有一个严重留出退步，后段 HTF 分别增加 81.9% 和 116.3%。 |
| 已选 HTF 路由头在历史 c3s4 上的回放 | 每组一个历史三循环工况；三个种子；选择后的诊断 | Parameter 1 future HTF RMSE 从 0.6112 降至 0.5755 K（5.85%）；Parameter 2 从 1.0714 降至 1.0087 K（5.86%）。受保护场在数值精度内保持不变。 | 仅作描述性结果。两个工况此前已打开，独立的按工况门槛未通过。 |
| 联合参数条件 SMA 读出头在历史 c3s4 上的回放 | 每组一个历史三循环工况；三个种子；选择后的诊断 | Parameter 1 SMA RMSE 从 1.5318 降至 1.4967 K（2.29%）；Parameter 2 从 1.7405 降至 1.6386 K（5.86%）。HTF RMSE 精确不变。 | 仅作描述性结果，不替换默认模型。 |

HTF 留一工况审计中的一折指一个留出**工况**，不是单个随机种子。每个工况先汇总三个种子的结果再统计折数；每个通过的工况折至少要有三个种子中的两个改善。总门槛要求每个 Parameter 组的后段 HTF 和 future HTF 至少各有四个工况折改善、future 场不退步，并精确保留登记的状态、SMA、入口和受保护 HTF 输出。修正后的审计重放了全部 30 个保存分支，没有新增训练或物理求解调用。

### 是否可以增加更多参数集？

兼容归档扩展包含 **10 个两循环工况**（每个 Parameter 组 5 个）和 **2 个三循环工况**（每组 1 个）。物理指纹、状态契约和场网格与当前 HRO 匹配，工况 ID 与当前 HRO 工况不重叠。按工况交叉验证没有使用三循环工况，但项目中另有选择后的审计已检查过这些历史工况，因此它们不再是独立测试数据。旧索引中的原始 MAT 文件本地不可用，但已核对源请求旁文件和归档清单；派生数据的导出流程也与当前 HRO 流程不同。因此现有归档支持两个参数组，不能提供独立的第三组。

推理包装器 [`parameter_routed_hro.py`](../SciML/models/v13/parameter_routed_hro.py) 接受显式的“标签—特征/检查点”映射。当前材料条件向量维度为 2（现行协议用 `[1, 0]` 和 `[0, 1]` 编码两个参数组），登记的训练筛选也只定义了这两组。只增加一个标签不会自动产生已训练或有物理意义的第三种条件。有效扩展需要新增兼容工况，并同步更新材料条件编码和训练协议。若后续扩展到更多参数集，建议让模型读取有文档依据的连续本构参数，并将参数集标签保留为元数据；即使如此，也必须使用留出的参数集验证后才能声称迁移能力。

若继续针对相同的每组五个工况折调参，这些折就会转为开发数据，不能产生新的泛化证据。当前默认 HRO 保持不变；SMA 读出头保留为未晋级的本地候选。取得另一参数集的独立兼容工况后再继续扩展。本次审计没有运行物理仿真，也没有更新 GitHub。

### 证据

- [按工况修正后的 HTF 交叉验证报告](HRO_PARAMETER_EXPANSION_CV_20261201.md)
- [交叉验证重放结果](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/summary.json)
- [参数条件 HTF 筛选](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/summary.json)
- [HTF 路由头选择后诊断](../evidence/local_studies/hro_parameter_routed_three_cycle_postselection_20261130_r1/summary.json)
- [参数条件 SMA 读出筛选](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)
- [历史 c3s4 SMA 读出回放](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)
- [归档工况兼容性审计](../evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/audit.json)
