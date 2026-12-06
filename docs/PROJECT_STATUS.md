# 项目进度与研究路线 / Project status and research roadmap

**审查日期：2026-12-03。** 原计划从数据契约和强基线出发，逐步建立可自主推演的状态模型、神经算子、逆问题与设计闭环。已完成 WP2 静态标量可靠性归档审计、54 对同工况的跨版本对照和 200 工况的加载力热场基准。两版首循环加载数据逐点一致，冷却换热差异最大。POD/Ridge 在固定预算下领跑四个加载场。独立泛化、预测能量闭合和新设计回验仍有实质缺口。 [WP2 审计](WP2_SCALAR_RELIABILITY.md) · [配对审查与加载基准](LOADING_FIELD_STUDY.md)

本轮 WP3–WP4 严格续接审计已完成。WP3 使用 3 个已有 HRO 检查点覆盖封存的 12 个工况和 42 个循环边界，序列化显式状态与学习型隐状态后全部精确续接；清零隐状态会改变全部 42 个续接轨迹。WP4 源代码到导出审计确认 hook 中的 9 个必需语义字段仍未进入旧版 exporter 和 63 工况 HDF5。进一步扫描 `gx101r1/Output` 下的 314 个同名工况目录，未找到精确匹配的隔离区请求或可回放原始文件；43 个隔离区工况均属于 Parameter 1，抽查请求还存在实现指纹和关键求解器设置差异。因此，物理重启归属、独立能量闭合和自主场到 COP 门禁继续开放。详见[WP3–WP4 续接审计](WP3_WP4_AUDIT_20261202.md)。

当前源级材料边界审计将 63 工况单循环索引和划分与带哈希的 12 工况历史扩展重新绑定。审计确认现有数据只有两个类别组：当前 Parameter 1/Parameter 2 工况数为 **56/7**，当前测试划分仅含 Parameter 1；历史扩展为 **6/6**，每组各有一个三循环工况。现有数据没有类别意义上的 Parameter 3，连续几何和运行变化也不重新命名为新组。本次审计没有训练或求解器调用，证据见[材料边界核验](../evidence/local_studies/material_generalization_boundary_20261203_r1/verification.json)。

WP2 当前源级失败关联边界也已完成核验。静态失败归档包含 270 条事件，其中 256 条物理设计事件全部与静态标量工况一致，另有 14 条属于独立的 solver-validation 范围。当前 63 例完整循环标量快照仍没有绑定失败标签列；其 54 个物理有效工况和 9 个无效工况（3 个物理有效性负例、3 个执行域失败、3 个已完成但不可导出负例）继续分开记录。当前标量快照与静态失败事件的 case ID 交集为 0，与 12 例 HRO 状态—场快照的精确 case ID 和规范化设计签名交集也均为 0。因此，静态风险标签不能迁移到当前标量快照或用于 HRO 失败预测。详见[WP2 失败关联边界核验](../evidence/local_studies/wp2_failure_linkage_boundary_20261203_r1/verification.json)。

The current WP2 failure-linkage boundary audit is complete. The static archive contains 270 events: all 256 physical-design events join consistently to the static scalar corpus, while 14 events belong to a separate solver-validation scope. The current 63-case full-cycle scalar snapshot still has no bound failure-label column. Its 54 physics-valid and 9 invalid cases (3 physical-validity negatives, 3 execution-domain failures and 3 completed non-exportable negatives) remain separate. The current scalar snapshot has zero case-ID overlap with the static failure archive and zero exact or canonical-signature overlap with the 12-case HRO state-field snapshot. Static risk labels therefore cannot be transferred to the current scalar snapshot or used as an HRO failure predictor. See the [WP2 failure-linkage boundary audit](../evidence/local_studies/wp2_failure_linkage_boundary_20261203_r1/verification.json).

WP4 隔离区脚本随后完成修正：审计现在同时报告所有同名目录中的精确请求哈希，而不是只报告合并隔离区。修正版在 63 个工况、314 个同名目录上复核得到 **63** 个精确匹配，全部位于声明 provenance 目录；provenance 外为 **0**，合并隔离区为 **0/43**。原始 artifact、`run_result.mat`、放热阶段/4 检查点和请求记录输出目录仍为 **0**。由于审计脚本在证据生成后继续做了输出指针修正，r1/r2 作为历史快照保留；按最终脚本重新生成并通过严格复核的结果保存在 [r3 复核证据](../evidence/local_studies/wp4_quarantine_candidate_scan_20261203_r3/verification.json)。

P0 第三循环传播审计的源代码哈希缺口也已修复。当前源代码 r5 只读回放复用了 3 个 HRO 检查点、2 个归档三循环工况和 6 种记忆清零模式，共 36 次受控回放；3 行梯度记录和持续记忆回放均通过，状态与场最大差值为 **0**，新增训练和物理求解器调用均为 **0**。梯度定位显示早段外侧 HTF 与 future 在记忆路径上相反，而中后段 HTF 与 future 同向；冷却阶段人工清零使 Parameter 1/2 的后段 HTF 误差分别上升 **39.9%/57.9%**，因此该结果支持保留状态保护参考，不支持把清零当作修复。详见 [r5 核验记录](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261203_r5/verification.json)。

The source-hash gap in the P0 third-cycle propagation audit is now closed. The
current-source r5 verify-only replay reused 3 HRO checkpoints, 2 archived
three-cycle cases and 6 memory-reset modes for 36 controlled rollouts. All 3
gradient rows and persistent replays passed with maximum state and field
differences of **0**; fresh training and solver calls were **0**. The gradient
diagnostic shows an early-outer HTF/future conflict in the memory path and
alignment for mid and late HTF. Artificial cooling stage resets increased late HTF
error by **39.9%/57.9%** for Parameter 1/2, so the protected-state reference
remains the default and reset deltas remain diagnostic. See the [r5
verification record](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261203_r5/verification.json).

The longer-horizon input audit is now closed at the data boundary. The
authoritative physical snapshot contains 10 two-cycle and 2 three-cycle cases,
with zero physical labels beyond cycle 3. Existing six-cycle and twelve-cycle
artifacts are model-only numerical-stability checks; they do not provide
physical truth. The corresponding task is `BLOCKED_INPUT` until new physical
exports or simulations are approved. The read-only evidence is in the
[hash-linked boundary audit](../evidence/local_studies/hro_long_horizon_input_audit_20261203_r1/verification.json),
with zero fresh training and solver calls.

更长循环输入边界审计已完成。权威物理快照包含 10 个两循环和 2 个三循环工况，第三循环之后的物理标签为 0。
现有六循环和十二循环文件只是模型内数值稳定性检查，不提供物理真值。相应任务在取得新的物理导出或仿真批准前标记为
`BLOCKED_INPUT`。只读证据见[哈希绑定边界审计](../evidence/local_studies/hro_long_horizon_input_audit_20261203_r1/verification.json)，
新增训练和求解器调用均为 0。

The latest WP3–WP4 continuation audit passed exact learned-runtime restart serialization for 3 existing HRO checkpoints across 12 sealed cases and 42 cycle boundaries. Zeroing the persisted hidden vector changed every continuation. The WP4 source-to-export audit found all 9 required semantic fields in the hook but none in the legacy exporter or archived 63-case HDF5. A broader scan of 314 same-case directories under `gx101r1/Output` found no exact quarantine request match or replayable raw files; the 43 quarantine cases are all from Parameter 1, and the inspected request differs in implementation fingerprints and key solver settings. Physical restart ownership, independent energy closure and autonomous field-to-COP prediction therefore remain open. See the [WP3–WP4 continuation audit](WP3_WP4_AUDIT_20261202.md) and [quarantine scan evidence](../evidence/local_studies/wp4_quarantine_candidate_scan_20261202_r2/verification.json).

The current-data-only material boundary audit binds the 63-case single-cycle index and split to the hash-linked 12-case historical expansion. It confirms exactly two categorical groups: current Parameter 1/Parameter 2 counts are **56/7**, the current test split contains Parameter 1 only, and the historical expansion contains **6/6** cases with one three-cycle case per group. No categorical Parameter 3 exists in the available data; continuous geometry and operating variation are not relabeled as a new group. The audit made zero training and solver calls and is recorded in [the material boundary evidence](../evidence/local_studies/material_generalization_boundary_20261203_r1/verification.json).

The WP4 quarantine audit was then corrected to count exact request hashes across every same-case directory. On the 63-case archive and 314 scanned directories, all **63** exact matches are confined to the declared provenance roots; the count outside provenance is **0** and the merge-quarantine count is **0/43**. The compact source artifact, `run_result.mat`, heat-rejection stage/cooling stage checkpoints and request-recorded output directories remain absent. Because the audit script's output pointer was refined after the earlier evidence was generated, the 2026-12-03 r1/r2 directories are retained as historical snapshots; the current strict replay is recorded in [the 2026-12-03 r3 evidence](../evidence/local_studies/wp4_quarantine_candidate_scan_20261203_r3/verification.json).

WP4's larger training-role operator screen then used the frozen 37/13/13 condition split without reading calibration or test field arrays. Six-fold OOF comparison across 37 training conditions found **0.457 ± 0.011 K** for the Fourier-feature operator, **0.478 ± 0.008 K** for the dense field MLP, **0.708 ± 0.050 K** for DeepONet and **1.153 K** for POD/Ridge. The MLP led on HTF and Parameter 2; the Fourier-feature operator led on aggregate field error, SMA and Parameter 1. All 54 neural checkpoints and six POD/Ridge folds passed independent replay, with maximum difference **5.68 × 10⁻¹⁴ K**. The 37-case cohort has only six Parameter 2 cases and does not test unseen-group transfer. The matched six-fold FNO2D continuation is complete; its result is summarized below. See the [WP4 training-role comparison](WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md) and [verification record](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/verification.json).

WP4 扩大训练角色内的算子对照后，沿用冻结的 37/13/13 工况划分，未读取校准或测试场数组。对 37 个训练工况进行六折 OOF 比较，Fourier 特征算子、稠密场 MLP、DeepONet 和 POD/Ridge 的全场 RMSE 依次为 **0.457 ± 0.011 K**、**0.478 ± 0.008 K**、**0.708 ± 0.050 K** 和 **1.153 K**。MLP 在 HTF 与 Parameter 2 上领先；Fourier 特征算子在合并全场、SMA 和 Parameter 1 上领先。54 个神经检查点和 6 折 POD/Ridge 均通过独立回放，最大差值为 **5.68 × 10⁻¹⁴ K**。队列中仅有 6 个 Parameter 2 工况，不能据此判断对未见参数组的迁移。同折六折 FNO2D 对照也已完成，结果摘要见下文。详见[WP4 训练角色内对照](WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md)及[复核记录](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/verification.json)。

The matched FNO2D used the same 37 training conditions and six case-grouped folds, with three seeds and 150 updates per fit (18 fits; 139.3 minutes). Its pooled full-field RMSE was **0.684 ± 0.077 K**, above the Fourier-feature operator (**0.457 ± 0.011 K**) and dense field MLP (**0.478 ± 0.008 K**), and slightly below DeepONet (**0.708 ± 0.050 K**). The main weakness was Parameter 2: one held-out condition reached **2.875 ± 0.315 K**, versus **0.987 ± 0.018 K** for the Fourier-feature operator and **0.905 ± 0.016 K** for the MLP. All 18 checkpoints replayed exactly; calibration and test fields remained unread, and no solver was called. Saved-OOF localization found opposite late-stage SMA biases and an early HTF error that decays after entry. A follow-up range audit found that the worst condition's pressure input was **1.642 MPa**, above its fold-training range of **0.724–1.289 MPa** and **4.21** fold-training standard deviations above the mean; its other five static controls and eight Heat-rejection/cooling stages side-state inputs were within range. A paired, one-seed `ln(pressure / 1 MPa)` screen across the same folds increased full-field RMSE by **1.39%** and SMA RMSE by **2.71%**, while HTF was essentially unchanged. This post-hoc screen does not support the pressure transform or establish a causal explanation. FNO2D remains a research candidate and is not promoted. See the [bilingual result and architecture report](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md), [Parameter 2 error localization](WP4_FNO2D_PARAMETER2_ERROR_LOCALIZATION_20261202.md), and [input diagnostics and transform screen](WP4_FNO2D_PARAMETER2_INPUT_DIAGNOSTICS_20261202.md).

A checkpoint-only fit-gap audit recomputed training predictions for all 18 FNO2D fits. Mean full-field RMSE was **0.559 K** on fold-training records and **0.628 K** on held-out records. The main exception was fold 6: the held-out Parameter 2 condition scored **2.875 K**, versus **0.714 K** across the five Parameter 2 training cases in that fold. Its pressure was above the fold's training support. All checkpoint replays were exact; the audit made no training or solver calls. This is descriptive evidence and does not show that longer training would fix an out-of-range condition. See the [bilingual fit-gap audit](WP4_FNO2D_TRAINING_FIT_GAP_20261202.md).

同折 FNO2D 使用相同的 37 个训练工况和六折工况分组，每折训练三个种子、每次更新 150 次（共 18 次拟合，耗时 139.3 分钟）。合并全场 RMSE 为 **0.684 ± 0.077 K**，高于 Fourier 特征算子（**0.457 ± 0.011 K**）和稠密场 MLP（**0.478 ± 0.008 K**），略低于 DeepONet（**0.708 ± 0.050 K**）。主要弱点出现在 Parameter 2：一个留出工况误差为 **2.875 ± 0.315 K**，而 Fourier 特征算子和 MLP 在同一工况上分别为 **0.987 ± 0.018 K** 和 **0.905 ± 0.016 K**。18 个检查点均精确回放；校准与测试场保持封存，物理求解器调用为零。存档 OOF 定位发现两个 SMA 阶段的后段偏差方向相反，HTF 入口后早段误差则逐步衰减。后续范围审计发现最差工况的压力为 **1.642 MPa**，高于该折训练范围 **0.724–1.289 MPa**，并高于折内均值 **4.21 个标准差**；其余五个静态控制量及 Heat-rejection stage、Cooling stage 的八项侧状态输入均在范围内。相同折分的单种子配对 `ln(pressure / 1 MPa)` 筛查使全场 RMSE 上升 **1.39%**、SMA RMSE 上升 **2.71%**，HTF 基本不变。该事后筛查不支持压力变换，也不能给出因果解释。FNO2D 保留为研究候选，不晋级为默认模型。详见[双语结果与架构报告](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md)、[Parameter 2 误差定位](WP4_FNO2D_PARAMETER2_ERROR_LOCALIZATION_20261202.md)及[输入诊断与变换筛查](WP4_FNO2D_PARAMETER2_INPUT_DIAGNOSTICS_20261202.md)。

只读检查点拟合差距审计对全部 18 个 FNO2D 拟合重新计算了训练记录预测。折内训练记录的全场 RMSE 均值为 **0.559 K**，留出记录为 **0.628 K**。主要例外是第 6 折：留出的 Parameter 2 工况误差为 **2.875 K**，而该折五个 Parameter 2 训练工况的均值为 **0.714 K**；该工况压力超出了该折训练范围。所有检查点回放均精确一致；审计没有新增训练或求解器调用。这是描述性结果，不能证明延长训练会改善输入超出范围的工况。详见[双语拟合差距审计](WP4_FNO2D_TRAINING_FIT_GAP_20261202.md)。

A three-seed continuation of the pressure-coordinate screen reused the same 37 training conditions and six folds (18 fits, 2,700 updates, estimated 138.97 CPU minutes). Replacing raw pressure with `ln(pressure / 1 MPa)` changed the pooled full-field, SMA and HTF RMSE by **−0.57%**, **−0.21%** and **−0.88%**, respectively, but the seed-level full-field changes ranged from **+1.39%** to **−2.76%** and the case-level pattern remained mixed. One Parameter 2 case worsened by about **10%** across the field metrics; the previously localized high-pressure case improved only on average and not uniformly by seed. The transform remains exploratory and FNO2D is not promoted. The completed 18-fit evidence was independently replayed after a JSON seed-key normalization repair; maximum replay difference was **0 K**, with zero new training and solver calls. See the [multiseed pressure-coordinate screen](WP4_FNO2D_LOG_PRESSURE_SCREEN_20261203.md) and [verification record](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/verification.json).

三种子压力坐标续接筛查沿用相同的 37 个训练工况和六折划分（18 次拟合、2,700 次更新，预计 CPU 时间 138.97 分钟）。将原始压力替换为 `ln(pressure / 1 MPa)` 后，合并全场、SMA 和 HTF RMSE 分别变化 **−0.57%**、**−0.21%** 和 **−0.88%**，但逐种子全场变化范围为 **+1.39%** 至 **−2.76%**，逐工况结果仍然混合。一个 Parameter 2 工况在三个场指标上约退步 **10%**；此前定位的高压力工况只在均值上改善，逐种子并不一致。该变换仍只作为探索性结果保留，FNO2D 不晋级。完成的 18 次拟合在修复 JSON 种子键序列化比较后通过独立回放，最大回放差值为 **0 K**，没有新增训练或求解器调用。详见[多种子压力坐标筛查](WP4_FNO2D_LOG_PRESSURE_SCREEN_20261203.md)和[核验记录](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/verification.json)。

A read-only support-response join then combined the verified six-case Parameter 2 input-range audit with the three-seed pressure screen. Only the **4c365b25** case was outside its fold-local pressure range (**1.642 MPa** versus **0.724–1.289 MPa**); it was also the largest raw FNO2D error (**2.875 K**). The six-case association is descriptive and is dominated by this one point: pressure support excess and raw FNO2D error have Spearman **+0.65**, while support excess and the log-pressure paired change have **−0.65**. The inside-range case **10329572** nevertheless worsened by **10.09%**, so pressure support does not make the log transform a general remedy. See the [pressure-support response audit](WP4_FNO2D_PRESSURE_SUPPORT_RESPONSE_20261203.md).

随后将已核验的 6 个 Parameter 2 工况输入范围审计与三种子压力筛查进行只读合并。只有 **4c365b25** 超出折内压力范围（**1.642 MPa**，对比 **0.724–1.289 MPa**），同时也是原始 FNO2D 误差最大的工况（**2.875 K**）。6 个工况的关联结果属于描述性证据并受这一个点主导：压力支持超出量与原始 FNO2D 误差的 Spearman 系数为 **+0.65**，与对数压力配对变化的系数为 **−0.65**。但范围内的 **10329572** 工况仍退步 **10.09%**，因此压力支持诊断不能把对数变换确立为普适修复。详见[压力支持范围响应审计](WP4_FNO2D_PRESSURE_SUPPORT_RESPONSE_20261203.md)。

The corrected archived HRO expansion fit the same 3.11M-parameter architecture on nested 8-case and 10-case cohorts, then evaluated three paired seeds on the two reserved three-cycle cases. At cycle 3, cooling stage, pooled SMA RMSE increased **5.77%** with all three seeds worse, while HTF RMSE decreased **3.87%** with all three seeds better. The regression localized primarily to the single Parameter 2 holdout, its middle radial band and late-time SMA field. Exact checkpoint, score and figure replay passed; the six fits used zero physical-solver calls and about 9.8 CPU minutes. This is a two-case archived sensitivity result, not parameter-transfer evidence or a model promotion. See the [bilingual expansion report](HRO_ARCHIVED_MULTICYCLE_EXPANSION_20261202.md) and [localized evidence](../evidence/local_studies/hro_archived_multicycle_expansion_20261202_r2/c3s4_localization.json).

修正后的归档 HRO 扩展对照使用嵌套的 8 工况和 10 工况队列拟合同一个 311 万参数架构，并在两个封存三循环工况上评估三个配对种子。第三循环·冷却阶段中，合并 SMA RMSE 上升 **5.77%**，三个种子均退步；HTF RMSE 下降 **3.87%**，三个种子均改善。退步主要定位在唯一的 Parameter 2 留出工况、中间径向带和后段 SMA 场。检查点、分数和图均精确回放通过；六次拟合没有物理求解器调用，CPU 时间约 9.8 分钟。这是仅含两个留出工况的归档数据敏感性结果，不构成参数迁移证据，也未晋级模型。详见[双语扩展报告](HRO_ARCHIVED_MULTICYCLE_EXPANSION_20261202.md)和[定位证据](../evidence/local_studies/hro_archived_multicycle_expansion_20261202_r2/c3s4_localization.json)。

Three low-rate continuation diagnostics then compared random case batches, equal Parameter-group exposure and decoder-only updates, with three seeds and 50 additional updates per branch. All three retained the HTF future-field guard; the branches passed **4/7, 3/7 and 4/7** scientific gates, respectively, and none was promoted. Balanced exposure failed the entry, state and Parameter 1 protections and did not remove the seed-sensitive SMA regressions. Decoder-only updates preserved state and entry predictions exactly but still failed the all-seed SMA targets. These are post-hoc diagnostics on the reused two-case cohort, so further tuning against those cases is deferred. The raw random-batch summary contains one non-standard `Infinity` for a relative phase-fraction change from a zero baseline; its source is preserved and a hash-linked strict-JSON derivative records that undefined value as `null`. See the [continuation analysis](HRO_ARCHIVED_MULTICYCLE_EXPANSION_20261202.md) and [derivative record](../evidence/local_studies/hro_archived_multicycle_case_exposure_20261202_r2/summary_rfc8259.json).

随后比较了随机工况批次、Parameter 组均衡暴露和仅更新解码器三种低学习率续训方式，每种方式使用三个种子并追加 50 次更新。三种方式均保住 HTF 后续场保护门，门禁通过数依次为 **4/7、3/7 和 4/7**，均未晋级模型。均衡暴露未通过入口、状态与 Parameter 1 保护，也没有消除种子敏感的 SMA 退步；仅更新解码器虽使状态与入口预测保持逐元素一致，仍未通过全种子 SMA 目标。该诊断复用了两个既有留出工况，因此在获得独立多循环评价队列前，不再据此调参。随机批次原始摘要含一个非标准 `Infinity`，对应零基准下未定义的相分数相对变化；原始文件予以保留，另有带哈希的严格 JSON 衍生文件将此值记为 `null`。详见[续训分析](HRO_ARCHIVED_MULTICYCLE_EXPANSION_20261202.md)和[衍生摘要](../evidence/local_studies/hro_archived_multicycle_case_exposure_20261202_r2/summary_rfc8259.json)。

The subsequent FNO2D case-grouped capacity screen used four folds over eight training cases, three seeds and 150 updates per fit. Its 93,650-parameter reference configuration reached **3.518 ± 0.271 K** pooled out-of-fold field RMSE; same-fold POD/Ridge reached **1.685 K**. All 36 neural checkpoints and eight baseline predictions replayed with zero maximum difference. No official test labels or physical-solver runs were used, and the screen did not promote a model. It is an internal architecture comparison, not independent generalization evidence. See [the bilingual report](FNO2D_CASE_CV_20261201.md).

随后完成的 FNO2D 按工况分组容量筛选使用 8 个训练工况进行四折交叉验证，三个种子分别训练，每次拟合 150 次更新。93,650 参数参考配置的汇总折外全场 RMSE 为 **3.518 ± 0.271 K**，同折 POD/Ridge 为 **1.685 K**。36 个神经检查点和 8 个基线预测均以最大差值 0 完成回放核验。未读取正式测试标签，也未运行物理求解器；本次筛选没有晋级模型。该结果属于内部架构对照，不能作为独立泛化证据。详见[双语报告](FNO2D_CASE_CV_20261201.md)。

在同一四折、三种子和每次 150 次更新预算下，新增的 MLP、DeepONet 与 Fourier 特征算子全场 RMSE 分别为 **0.840 ± 0.019 K**、**1.014 ± 0.013 K** 和 **0.867 ± 0.021 K**，同折 POD/Ridge 为 **1.685 K**。36 个检查点通过独立回放核验，最大差值 `5.68e-14`；未读取正式测试标签，也未运行物理求解器。输入标准化在不同架构间不完全相同，MLP 参数量也明显更大，因此结果仅用于内部筛选。详见[完整对照报告](OPERATOR_CASE_GROUPED_PARITY_20261201.md)。

A follow-up matched fold-local condition, entry-field and residual-target scaling for the 93,650-parameter FNO2D. Its pooled out-of-fold field RMSE fell from **3.518 ± 0.271 K** to **1.933 ± 0.229 K** across the same four case-grouped folds and three seeds. It remains above same-fold POD/Ridge (**1.685 K**) and the MLP, Fourier-feature operator and DeepONet. All 12 checkpoints replayed exactly; the verify-only audit recomputed metrics and artifact hashes with zero training, test-label or solver access. This closes the input-scaling mismatch in the WP4 comparison, while the small cohort and unequal per-update compute still preclude model promotion. See the [updated comparison](OPERATOR_CASE_GROUPED_PARITY_20261201.md).

随后为 93,650 参数的 FNO2D 匹配了折内控制量、入口场和残差目标尺度。在相同的四个工况分组折和三个种子上，其汇总折外全场 RMSE 从 **3.518 ± 0.271 K** 降至 **1.933 ± 0.229 K**，但仍高于同折 POD/Ridge（**1.685 K**）、MLP、Fourier 特征算子和 DeepONet。12 个检查点均精确回放；只核验流程重新计算指标和文件哈希，没有训练、测试标签或求解器访问。本轮闭合了 WP4 对照中的入口输入尺度差异，但小样本和每次更新计算量不一致仍不支持模型晋级。详见[更新后的算子对照](OPERATOR_CASE_GROUPED_PARITY_20261201.md)。

A cross-fitted POD/Ridge-plus-neural-residual screen then compared FNO2D, a dense MLP, DeepONet and a Fourier-feature operator under the same four case-grouped folds and three-seed, 150-update budget. The FNO2D correction reached **1.705 ± 0.222 K**, slightly above POD/Ridge alone (**1.685 K**), with higher error on six of eight held-out cases. Dense MLP, DeepONet and Fourier-feature corrections reached **1.037 ± 0.003 K**, **1.136 ± 0.028 K** and **1.054 ± 0.043 K**. Each improved on the low-rank base but remained above its corresponding direct predictor. All 48 checkpoints passed replay with maximum difference **3.41e-13**; there were no solver calls or official test-label reads. The result does not promote a model and is documented in the [bilingual residual-screen report](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md).

随后开展 POD/Ridge 加神经残差的交叉拟合筛选，在相同的四个工况分组折、三个种子和每次 150 次更新预算下比较 FNO2D、稠密 MLP、DeepONet 与 Fourier 特征算子。FNO2D 校正结果为 **1.705 ± 0.222 K**，略高于 POD/Ridge 单独使用的 **1.685 K**，并在 8 个留出工况中的 6 个出现误差增加。稠密 MLP、DeepONet 与 Fourier 特征校正分别为 **1.037 ± 0.003 K**、**1.136 ± 0.028 K** 和 **1.054 ± 0.043 K**，都优于低秩基底，但仍高于各自的直接预测模型。48 个检查点均通过回放，最大差值为 **3.41e-13**；没有求解器调用或正式测试标签读取。本次不晋级模型，详见[双语残差筛选报告](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md)。

A compact FNO2D follow-up reduced the residual corrector from 93,650 to 6,546 parameters. Across the matched four folds and three seeds, its full-field RMSE was **1.705 ± 0.063 K**, with lower seed variation but no improvement over POD/Ridge (**1.685 K**). SMA error increased and HTF error decreased, and six of eight held-out cases remained worse than the base. All 12 checkpoints passed independent replay at **3.41e-13 K** maximum difference; no physical solver or official test labels were used. The capacity-only reduction is not promoted; results and evidence are in the [bilingual report](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md).

紧凑 FNO2D 后续筛选将残差校正器参数量从 93,650 降至 6,546。在匹配的四折、三个种子上，全场 RMSE 为 **1.705 ± 0.063 K**；种子间波动降低，但仍未优于 POD/Ridge（**1.685 K**）。SMA 误差上升、HTF 误差下降，且 8 个留出工况中的 6 个仍差于基底。12 个检查点均通过独立回放，最大差值 **3.41e-13 K**；未调用物理求解器或读取正式测试标签。该单纯缩减模型规模的方案不晋级，详见[双语报告](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md)。

Localization of the saved compact-FNO2D predictions shows a clear late-time trade-off: over normalized time 0.6–1.0, HTF RMSE increased **56.5%** and SMA RMSE increased **11.0%** against POD/Ridge, while early-post-entry HTF RMSE decreased **12.0%**. HTF improved in both archived Heat-rejection stage cycle blocks and regressed in both Cooling stage blocks. This identifies late-time, stage-dependent correction as the next WP4 hypothesis; it remains descriptive evidence from the same eight-case cohort. The localization output was independently recomputed from saved OOF predictions with no training or solver calls.

对紧凑 FNO2D 存档预测的定位显示明显的后期误差权衡：归一化时间 0.6–1.0 内，HTF 与 SMA RMSE 相对 POD/Ridge 分别增加 **56.5%**、**11.0%**，而入口后早段 HTF RMSE 降低 **12.0%**。HTF 在两个归档 Heat-rejection stage 循环块均改善，在两个 Cooling stage 块均退步。这将“后期、分阶段校正”确定为下一项 WP4 待验证假设；当前证据仍是同一 8 工况队列上的描述性分析。误差定位已从存档折外预测独立重算，没有训练或求解器调用。

A radial replay of the same saved predictions found that Parameter 2 outer-band late Cooling stage HTF RMSE remained **1.836–2.053 K** across the compact, weighted and learned-gate FNO2D correctors, versus **1.490–1.503 K** for POD/Ridge. Their residual directions were anti-aligned with the correction needed to remove the POD/Ridge error. This strengthens the case for retaining POD/Ridge as the regional reference; it does not validate a learned regional gate. The 36-record audit used no training, solver or official test-label access. See the [radial report](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md) and [verified evidence](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/verification.json).

对同一批保存预测所做的径向回放发现，Parameter 2 冷却阶段后段外侧区域的 HTF RMSE 在紧凑、加权及学习门控 FNO2D 下仍为 **1.836–2.053 K**，高于 POD/Ridge 的 **1.490–1.503 K**。残差方向与抵消 POD/Ridge 误差所需的校正方向相反。因此该区域继续保留 POD/Ridge 作为参考；这不等于已验证可学习的区域门控。36 条记录的审计没有新增训练、求解器或正式测试标签访问。详见[径向诊断报告](POD_RIDGE_NEURAL_RESIDUAL_SCREEN_20261201.md)与[核验证据](../evidence/local_studies/pod_ridge_late_htf_radial_diagnostic_20261201_r2/verification.json)。

A fold-local support-distance audit of the existing SMA readout CV found that two of its three regressed conditions were the farthest from their fitting conditions within their Parameter Set. The remaining failed condition had the smallest distance and lay within every feature's training range, while a second-farthest condition improved in all seeds. Thus this score cannot serve as a standalone rejection rule. No model or solver was run; the existing folds remain internal diagnostics. See the [Parameter-set audit](HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md) and [support-distance verification](../evidence/local_studies/hro_parameter_sma_support_distance_20261201_r1/verification.json).

现有 SMA 读出交叉验证的折内支持距离审计显示，三个退步工况中的两个，在各自 Parameter 组内距拟合工况最远；但另一个退步工况的距离最小、四项特征均位于训练范围内，而距离第二远的工况却在全部种子上改善。因此该指标不能单独作为拒绝预测规则。本次未训练模型或运行求解器；原折仍仅属内部诊断。详见[参数组审计](HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md)和[支持距离核验](../evidence/local_studies/hro_parameter_sma_support_distance_20261201_r1/verification.json)。

The WP2 static scalar reliability audit, the 54-condition solver-version audit and the 200-condition loading-field benchmark are complete. First loading agrees pointwise across the paired archives. Cooling exchange shows the largest differences. POD/Ridge has the lowest loading-field errors under the fixed protocol. Independent generalization, predictive energy closure and verification of new designs remain open. [WP2 scalar audit](WP2_SCALAR_RELIABILITY.md) · [Paired audit and loading benchmark](LOADING_FIELD_STUDY.md)

The current WP2-WP4 archive and low-cost model evidence has been reconciled in a [readiness audit](../evidence/local_studies/wp2_wp4_readiness_20261123_r2/readiness.json). The audit preserves four open boundaries, including unseen-material/generalization evidence, port-level energy closure, linked failure labels and the HTF-field trade-off in the confirmed state-priority spatial recipe.

The strict WP0–WP6 review is maintained in the [project readiness matrix](PROJECT_READINESS_20261124.md).

The latest strict matrix is [readiness.json](../evidence/local_studies/project_readiness_20261203_r131/readiness.json). It records **104** reconciled evidence records, zero fresh solver calls for the current audit bundle and nine open scientific or release boundaries. The current-source energy contract matrix now separately binds the relocated 63-case archive, the 2026-12-02 source-semantics audit and the WP4 exporter matrix; its [verification record](../evidence/local_studies/hro_energy_contract_matrix_20261203_r3/verification.json) confirms 63 cases, 126 exchange stages, eight open boundaries, finite required trajectories and zero training or solver calls. The hook-to-export energy audit, quarantine scan, FNO2D fit-gap and pressure-support audits, multiseed pressure-coordinate screen, terminal-memory composite long-horizon profile, FNO2D resolution diagnostic, the latest HTF objective-alignment audits and current/history release scans are included, while independent energy closure remains unresolved.

The historical WP2, WP3 and WP4 summaries and legacy `.pt` weights are retained. The [archive-component audit](../evidence/local_studies/wp2_wp4_archive_components_20261127_r1/audit.json) records their legacy format boundary. A current WP2–WP4 replay was recovered from the adjacent archived dataset and passed the integrity audit with exact checkpoint round-trips. The [recovery record](../evidence/local_studies/wp2_wp4_replay_recovery_20261127_r2/replay.json) records one existing-data training run, 63 cases with a 37/13/13 split and zero physical-solver calls. The [technical replay report](WP2_WP4_REPLAY_REPORT.md) records the architecture, parameter counts and same-split metrics.

The latest low-cost HRO follow-up targeted the third-cycle HTF entrance spike with a
`Cycle 2 · Cooling stage` early-time, outer-radial proxy. The selected 0.05 continuation improved the
targeted historical `Cycle 3 · Cooling stage` window by 22.89%, but increased full `Cycle 3 · Cooling stage` HTF future
RMSE by 2.43% and entry RMSE by 3.44%; it remains a diagnostic branch and was not
promoted. See [the early-outer HTF result](HRO_HTF_EARLY_OUTER_RESULTS.md).

A matched-control internal screen then separated auxiliary-gradient effects from
ordinary continuation. The same-seed, same-RNG 0.05 branch reduced the internal
early-outer HTF metric by 18.87%, but increased mid-time HTF RMSE by 53.60% over
all radii and 77.03% over the outer radius; HTF entry increased 12.14%. The
candidate failed the per-material and per-seed gates and was rejected without
opening the historical test cohort. See
[the matched-control report](HRO_HTF_EARLY_OUTER_MATCHED_RESULTS.md).

The subsequent checkpoint-only Cycle 3 · Cooling stage HTF gradient audit found a mean cosine of
**−0.728** between the early-outer and complete-future objectives at the
composite source, while the mid-time objective aligned at **0.929**. Relative
to matched ordinary continuation, the early-outer branch lowered historical
early-outer normalized RMSE by **15.31%** and raised future, entry, and mid-time
RMSE by **7.98%**, **4.61%**, and **24.57%**. Parameter movement was centered
on the transition and memory paths. This evidence supports a future matched
screen using an all-radius mid-time HTF proxy. The diagnostic report is
[HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md](HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md).

A fitting-split proxy audit then measured mean cosine **0.680** between the
proposed `Cycle 2 · Cooling stage` mid-time HTF objective and complete future HTF across all three
seeds. The entry cosine was weak and mixed at **−0.046**, so the prepared
screen protects the entry objective. The early-outer and mid-time objectives
were opposed for all seeds. See
[HRO_HTF_MID_PROXY_GRADIENT.md](HRO_HTF_MID_PROXY_GRADIENT.md).

The approved matched mid-time screen completed six branches with 120 updates
per branch and exact replay. The candidate reduced internal mid-time HTF RMSE
by **4.67%** over all radii and **5.93%** over the outer radius, while the
combined future-field change was **−0.07%**. Entry HTF and early-outer HTF
increased by **0.20%** and **0.49%**, and one material-stratified future-field
seed regressed. The candidate therefore failed the strict selection gates and
was not promoted or opened on the historical test cohort. See
[the matched mid-time report](HRO_HTF_MID_MATCHED_RESULTS.md).

A stronger matched mid-time screen then tested projection strength 0.05 with
the same six-branch budget. It reduced internal mid-time HTF RMSE by **9.92%**
over all radii and **11.71%** over the outer radius, while the aggregate future
field changed by **−0.09%** and the largest state-block change was **+0.31%**.
The early-outer metric increased **0.98%**, and seed-wise entry, mid-window and
material-field gates were not all non-regressive. The checkpoint is retained
as a dose-response diagnostic and is not promoted. See
[the stronger mid-time report](HRO_HTF_MID_STRENGTH_RESULTS.md).

An explicit early-outer HTF protection was then added to the 0.05 mid-time
screen. The candidate improved early-outer HTF by **2.00%**, mid-time HTF by
**4.06%**, and combined future field error by **0.22%**. The early-outer gate
passed for every seed, while Parameter 2 HTF entry rose **3.36%** and HTF4 state
error rose **1.73%**. The material and seed-wise gates therefore still failed.
The branch is retained as a diagnostic checkpoint and the default remains
unchanged. See [the boundary-protected report](HRO_HTF_MID_BOUNDARY_PROTECTED_RESULTS.md).

A Parameter 2-entry protection was then added to the same 0.05 continuation. The
candidate improved Parameter 2 HTF entry by **0.32%**, mid-time HTF by **3.37%** and
combined future field error by **0.23%**, with HTF4 state error improving
**0.47%**. The aggregate entry and early-outer conditions passed, but one seed
regressed in Parameter 2 HTF entry and another in Parameter 2 mid-time HTF. The branch is
retained as a diagnostic checkpoint and the default remains unchanged. See
[the Parameter 2-entry report](HRO_HTF_MID_PARAMETER2_ENTRY_PROTECTED_RESULTS.md).

A weight-2 Parameter 2-entry continuation was also screened. Its aggregate metrics
matched the weight-1 branch to floating-point roundoff and the same seed-wise
gate failed. The active-set protection is direction-based in this setting, so
scalar weight scaling did not change the projected update. The branch is
retained as a negative diagnostic and the default remains unchanged. See [the
weight-screen report](HRO_HTF_MID_PARAMETER2_ENTRY_WEIGHTED_RESULTS.md).

Material-stratified batches were then tested at strengths 0.05 and 0.02, with
one Parameter 1 and one Parameter 2 fitting case in every update. The light branch reduced
combined future regression to **0.01%** and Parameter 2 entry error by **0.31%**, but
one Parameter 2 seed still regressed in the mid-time field. Adding a direct Parameter 2
mid-time protection produced only floating-point-level changes. These branches
remain diagnostic and the default is unchanged. See [the material-stratified
report](HRO_HTF_MATERIAL_STRATIFIED_RESULTS.md).

当前 WP2–WP4 归档与低成本模型证据已在[就绪审计](../evidence/local_studies/wp2_wp4_readiness_20261123_r2/readiness.json)中统一核对。审计保留四项开放边界，包括未见材料/独立泛化、端口级能量闭合、绑定失败标签以及已确认的状态优先空间方案中的 HTF 场取舍。

最新低成本 HRO 后续筛选针对第三循环 HTF 入口尖峰，使用 `Cycle 2 · Cooling stage` 早段外侧径向
代理目标。获选 0.05 分支使历史 `Cycle 3 · Cooling stage` 目标窗口下降 22.89%，但完整 `Cycle 3 · Cooling stage`
HTF future RMSE 上升 2.43%、入口 RMSE 上升 3.44%，因此仍作为诊断分支保留，
没有升级为默认模型。详见[早段外侧 HTF 结果](HRO_HTF_EARLY_OUTER_RESULTS.md)。

随后增加匹配普通续训对照，在相同种子和随机采样序列下分离辅助梯度的作用。强度
0.05 分支使内部早段外侧 HTF 指标下降 18.87%，但中段 HTF 全半径和外侧 RMSE
分别增加 53.60% 和 77.03%，HTF 入口增加 12.14%。候选未通过逐材料、逐种子门禁，
没有打开历史测试集即被拒绝。详见[匹配对照报告](HRO_HTF_EARLY_OUTER_MATCHED_RESULTS.md)。

随后进行的 Cycle 3 · Cooling stage HTF 检查点梯度审计显示，复合来源处早段外侧目标与完整 future
目标的平均余弦为 **−0.728**，而中段目标与 future 的平均余弦为 **0.929**。
相对于匹配普通续训，早段外侧分支使历史早段外侧归一化 RMSE 下降 **15.31%**，
但 future、入口和中段 RMSE 分别上升 **7.98%**、**4.61%** 和 **24.57%**。
参数变化集中在状态转移和记忆路径。下一轮匹配筛选应优先采用全半径中段 HTF
代理目标。详见[HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md](HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md)。

随后在拟合集上审计拟议的 `Cycle 2 · Cooling stage` 中段全半径 HTF 代理。它与完整 future HTF 的三种子
平均余弦为 **0.680**，与入口目标的余弦为 **−0.046**，因此下一轮继续保护入口目标。
早段外侧和中段目标在三个种子上均为反向。详见[HRO_HTF_MID_PROXY_GRADIENT.md](HRO_HTF_MID_PROXY_GRADIENT.md)。

获批的匹配中段筛选完成了六个分支，每个分支追加 120 次更新，并通过精确回放。候选使
内部中段 HTF 全径向 RMSE 降低 **4.67%**、外侧 RMSE 降低 **5.93%**，综合未来场变化为
**−0.07%**。HTF 入口和早段外侧 HTF 分别上升 **0.20%** 和 **0.49%**，且一个材料分层
未来场种子退步。因此候选未通过严格选择门禁，没有晋级，也没有打开历史测试工况。详见
[匹配中段报告](HRO_HTF_MID_MATCHED_RESULTS.md)。

随后完成的边界平衡筛选把早段外侧 HTF 目标以 0.15 权重加入中段目标。候选使早段外侧
HTF 降低 **1.48%**，综合未来场降低 **0.12%**，但 HTF 入口上升 **1.70%**，中段外侧
HTF 上升 **0.25%**，状态最大均值退步 **0.98%**。候选未通过入口、逐种子中段和材料
分层未来场门禁，未晋级。逐材料、逐种子失败位置已记录在[边界失败归因审计](../evidence/local_studies/hro_htf_boundary_failure_attribution_20261128_r1/audit.json)。详见[边界平衡报告](HRO_HTF_BOUNDARY_BALANCED_RESULTS.md)。

随后用相同六分支预算测试了更强的中段投影强度 0.05。内部中段 HTF 全径向和外侧
RMSE 分别降低 **9.92%** 和 **11.71%**，综合未来场变化为 **−0.09%**，最大状态块变化
为 **+0.31%**。早段外侧指标上升 **0.98%**，逐种子入口、中段和材料场门禁没有全部
保持不退步。因此该检查点只保留为剂量响应诊断，不改变默认模型。详见[更强中段结果](HRO_HTF_MID_STRENGTH_RESULTS.md)。

随后在强度 0.05 的中段筛选中加入了显式早段外侧 HTF 保护。候选使早段外侧 HTF、
中段 HTF 和综合未来场分别改善 **2.00%**、**4.06%** 和 **0.22%**。早段外侧逐种子
门禁全部通过，但 Parameter 2 HTF 入口增加 **3.36%**，HTF4 状态误差增加 **1.73%**，材料
和逐种子门禁仍未全部通过。该分支保留为诊断检查点，默认模型不变。详见[边界保护结果](HRO_HTF_MID_BOUNDARY_PROTECTED_RESULTS.md)。

随后在相同强度的续训中加入 Parameter 2 HTF 入口保护。候选使 Parameter 2 HTF 入口、中段 HTF 和综合未来场
分别改善 **0.32%**、**3.37%** 和 **0.23%**，HTF4 状态误差改善 **0.47%**。整体入口和早段外侧
条件通过，但一个种子的 Parameter 2 HTF 入口、另一个种子的 Parameter 2 中段 HTF 仍有退步。该分支保留为
诊断检查点，默认模型不变。详见[Parameter 2 入口保护结果](HRO_HTF_MID_PARAMETER2_ENTRY_PROTECTED_RESULTS.md)。

随后筛选了 Parameter 2 入口保护权重 2.0。其整体指标与权重 1.0 分支只有浮点舍入级差异，逐种子门禁
仍然失败。当前主动集保护在这一配置中由梯度方向决定，单纯缩放权重没有改变投影更新。该分支
保留为负面诊断，默认模型不变。详见[Parameter 2 入口权重结果](HRO_HTF_MID_PARAMETER2_ENTRY_WEIGHTED_RESULTS.md)。

随后使用材料分层批次测试强度 0.05 和 0.02，每次更新固定包含一个 Parameter 1 和一个 Parameter 2 拟合工况。
低强度分支把综合未来场退步降到 **0.01%**，并使 Parameter 2 入口误差改善 **0.31%**，但一个 Parameter 2
种子的中段场仍有退步。增加显式 Parameter 2 中段保护后只有浮点舍入级变化。相关分支保留为诊断检查点，
默认模型不变。详见[材料分层结果](HRO_HTF_MATERIAL_STRATIFIED_RESULTS.md)。

随后完成的 HTF 中段候选定位审计显示，退步主要沿 `transitions`、`memory_projection` 和
`recurrence` 参数块传播。Parameter 2 中段保护在三个种子上几乎总是同向，保护前后只有浮点尺度差异。
解码器局部辅助更新使 HTF 入口、早段外侧和 future HTF 分别改善 **0.69%**、**2.19%** 和
**0.31%**，但中段全径向和外侧误差分别增加 **0.46%** 和 **1.33%**，逐种子中段门禁失败，
因此没有晋级。随后完成的 `transitions.4` 局部筛选使 future HTF 变化 **+0.001%**，中段
误差增加 **0.05%**、外侧误差增加 **0.18%**，并触发逐种子入口和材料场门禁失败。详情见
[HTF 中段候选定位](HRO_HTF_MID_CANDIDATE_LOCALIZATION.md)。

随后完成的冷却阶段冻结流体读出筛选把辅助更新限制在零初始化的冷却阶段流体残差头。共享读出头在强度
0.10 和 0.20 下使内部 HTF 中段误差分别降低 **32.43%** 和 **33.32%**，但材料条件未来场和
逐种子中段门禁失败。材料条件读出头将中段误差分别降低 **32.67%** 和 **33.58%**，状态和入口
保持安全，但逐材料 future HTF 仍有种子退步，严格门禁没有通过。六个分支各使用 120 次更新，
物理求解器调用为 0，所有 checkpoint 回放通过，未打开封存测试集。该架构作为诊断扩展保留，
保护状态参考和公共默认均不变。详见[冷却阶段 HTF 适配器结果](HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md)。

随后进行的校正冷却阶段适配器梯度审计冻结了除冷却阶段材料条件解码头之外的所有参数。future 与 Parameter 2 中段目标平均余弦为
**0.387/0.472**，入口目标在该头上为 null 梯度，Parameter 1 与 Parameter 2 中段方向为 **−0.455/−0.183**。加入材料平衡 future 项的
两项 6 分支筛选使内部中段误差下降 **34.40%/34.27%**，但逐材料 future 和逐种子中段门禁仍失败。因此冷却阶段读出适配器
仍没有晋级，保护状态参考继续作为公共默认。详见[冷却阶段 HTF 适配器结果](HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md)。

随后增加材料专家冷却阶段解码头，为 Parameter 1 和 Parameter 2 使用互不共享的零初始化读出参数。6 个分支、3 个种子、每支 120 次更新只训练专家头，
内部中段 HTF 代理下降 **35.87%/34.67%**，状态和入口保持数值精度范围内不变，但逐材料 future 和逐种子中段门禁仍失败。
选择后 Cycle 3 · Cooling stage 审计显示拟合联合目标与 future 平均余弦为 **−0.755/−0.748**，早段外侧与 future 为 **−0.530/−0.492**，Parameter 1 与 Parameter 2
future 梯度因参数块分离而为 0。材料分离消除了直接跨材料耦合，却没有解决拟合目标与第三循环 future 的冲突。该架构保留为诊断扩展，保护状态参考和公共默认不变。
详见[冷却阶段 HTF 适配器结果](HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md)。

对早段外侧分支又进行了预测空间时间斜坡审计，强制入口时刻修正为 0。5×5 幅度—斜坡网格中没有组合同时满足逐材料、逐种子 future 不退步和局部早段改善，最佳聚合 future 下降约 **0.72%** 但中段误差增加 **4.98%**。因此简单后处理门控不进入模型默认，下一步若继续应转向可训练的转移感知门控，并预先登记相同严格门禁。详见[时间门控审计](../evidence/local_studies/hro_htf_early_outer_time_gate_20261130_r1/results.json)。

WP0–WP6 的严格审查见[项目就绪矩阵](PROJECT_READINESS_20261124.md)。

最新严格矩阵见 [readiness.json](../evidence/local_studies/project_readiness_20261203_r131/readiness.json)。当前矩阵整合 **104** 条证据记录，该审查没有新增物理求解器调用，仍保留 9 项科学或发布边界。新增的当前源级能量契约矩阵[核验记录](../evidence/local_studies/hro_energy_contract_matrix_20261203_r3/verification.json)绑定迁移后的 63 工况归档、126 个换热阶段，记录 8 项开放边界，并确认必需轨迹有限、训练调用为 0、求解器调用为 0。hook 到 exporter 的能量审计、隔离区扫描、FNO2D 拟合差距与压力支持响应审计、三种子压力坐标筛查、严格语义 manifest 门禁、复合候选终端记忆剖面、FNO2D 分辨率诊断、HTF 中段定位、冷却阶段读出适配器、材料专家冷却阶段筛选、Parameter 1/Parameter 2 联合 SMA 读出、三循环选择后审计、Parameter 1 后段径向筛选、Cycle 3 · Cooling stage 专家头梯度与记忆敏感性审计、早段外侧时间门控审计、HTF 时间门控残差三种子确认及留出回放和当前/历史发布扫描均已纳入，但独立能量闭合仍未解决。

历史 WP2、WP3 和 WP4 摘要及旧版 `.pt` 权重仍被保留。[归档组件审计](../evidence/local_studies/wp2_wp4_archive_components_20261127_r1/audit.json)明确记录了旧版格式边界。当前 WP2–WP4 回放已从相邻归档数据集恢复，并通过完整性审计，所有 checkpoint 回放逐点一致。[恢复记录](../evidence/local_studies/wp2_wp4_replay_recovery_20261127_r2/replay.json)记录了一次既有数据训练、63 个工况的 37/13/13 划分和 0 次物理求解器调用。[技术回放报告](WP2_WP4_REPLAY_REPORT.md)记录模型架构、参数规模和同一划分下的指标。

## 最早的方案与正式编号

| 原始文件（相对工作区） | 用途 |
|---|---|
| `Workspace_Management/SciML_SMA_Project_Reference_Report_v1.0.docx` | 找到的最早参考稿。第 8 节要求比较回归、PCA/MLP 或时序网络、DeepONet、固定网格 FNO 和图模型。第 9 节给出 3/6/12 个月路线，先做加载基线，再发展带热力学和滞回约束的算子，最后探索多保真、主动学习和受约束设计。第 12 节列出近期行动。 |
| `gx101r1/Docs/AI_SciML_项目正式规划报告.md` | 早期 Markdown 规划。第 5–7 节细化标量代理、混合状态模型、时空算子和六个月执行顺序。 |
| `gx101r1/Docs/AI_SciML_项目正式参考报告_v2.0.md` | 正式工作包表。第 6 节明确列出 **WP0–WP6**，第 9 节给出指标和消融，第 10 节给出逐月交付，第 14 节规定复现和版本治理。 |
| [既有数据闭环报告](../SciML/docs/learning_closed_loop_report/README.md) | 后来的学习交付有第 01–15 章。第 12、13、14 章分别是复现、排错和独立扩展。第 15 章还有 13 项原规划对照和 R00–R15 的验收索引。 |

在核验的原稿、正式工作包表和后续需求中，**没有发现单独的 WP7–WP14**。长期方向和第 14 章的扩展题仍然列入下文。2026 年 9 月调整为现有数据范围，63 例已足够支撑该阶段。既有完整学习交付当时通过终审，技术链可复现。原计划中的独立求解器回验、工程安全和论文级外推仍按各自证据判断。[原计划与验收对照](<../SciML/docs/learning_closed_loop_report/15_结果总览与闭环审查.md>)

## 工作包逐项盘点

| 工作包 | 已有实现和结果 | 尚需完善 |
|---|---|---|
| **WP0 求解器基线** | 历史冻结提交 `67ee636` 有指定配置下的 1–3 循环、严格分段和精确重启记录。已恢复 HRO 历史参数及关键实现的哈希。 | 任何后续数据要绑定选定物理版本、配置与输出契约。未受哈希记录的依赖和实际运行环境仍需兼容性核对。长循环、亚循环滞回、独立 FE 或实验属于后续研究。[历史实现审查](HRO_RESEARCH_DESIGN.md) |
| **WP1 数据与切分** | 最早的加载档案有 3,840 条标量记录、20 条算子检查点及 270 条失败事件。当前单循环 63 个独立工况，按工况分为 37/13/13。历史多循环 12 例，8 例两循环拟合，4 例开发评价，其中 2 例三循环。加载基准已从历史全场档案提取 200 个不同的单循环工况，并锁定 140/30/30 划分。 | 扩展工作沿用工况级隔离和版本来源记录，分别评价加载、失败事件、完整单循环和多循环。留出工况从预训练和后处理拟合中同时排除。已核验的四个完整循环归档均为固定 $R/t=200$。 [档案核验](../evidence/project_corpus_audit_20261121.json) · [数据说明](DATA_CARD.md) |
| **WP2 标量代理与可靠性** | 静态设计规律子任务已核验四种切分、1,176 条原始指标和 392 条聚合指标。几何留出对潜热、加载功和应力退化最大，材料留出下热功比和无效设计排序较弱。63 例完整循环快照的 37/13/13 切分、五个归档目标和辅助 $W_{total,COP}$ 恒等关系均已核验；失败标签对账为 54 个有效、9 个无效工况。训练角色内 29 个有效 OOF 工况的等样本量记录替换比较中，汇总五个目标有三项误差升高、两项降低；逐工况归因显示 Parameter 1 五项目标的组均值 MSE 均升高，Parameter 2 结果混合且仅 4 例。直接 COP 输出与 $Q_{cool}/W_{total,COP}$ 后处理的低成本对照已核验，后处理在两种训练策略的汇总 OOF 上均退步。训练期恒等约束又完成 48 次拟合：恒等残差下降 **28.7%–70.3%**，但 COP RMSE 增加 **2.5%–20.6%**，因此没有候选晋升，直接五目标输出仍是参考。新增掩码回归—来源状态多任务筛选完成 **60 次拟合、180 个网络**；共享分类头未优于掩码回归控制组，状态 OOF 平均精确率 **0.358/0.317**，低于独立 Logistic 的 **0.404**，因此不晋升。[标量可靠性审计](WP2_SCALAR_RELIABILITY.md) · [多任务筛选报告](WP2_FAILURE_AWARE_MULTITASK_20261202.md) · [多任务证据](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/summary.json) · [完整循环契约](../evidence/local_studies/wp2_full_cycle_scalar_20261123/audit.json) · [逐工况归因证据](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/summary.json) · [COP 后处理证据](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/summary.json) · [训练期恒等约束证据](../evidence/local_studies/wp2_cop_identity_loss_20261202_r1/summary.json) | 静态设计规律与完整循环性能继续分开评价。完整循环的独立失败标签可靠性、独立端口能量项和新设计确认仍未闭合；现有 OOF 分析不能证明新设计或跨参数组泛化。没有依据晋升任一训练记录策略，也不应将有一个无效测试工况参与的早期 COP RMSE **0.0627 / 0.0192** 当作当前有效性能结论。共享来源状态多任务低成本筛选未改善现有基线，来源标签仍混合多种记录状态，不应作为已校准的新设计失效判定。[失败风险审计](WP2_FAILURE_RISK_THRESHOLD_AUDIT.md) · [能量契约](WP4_FIELD_ENERGY_CONTRACT.md) · [外推对照](<../SciML/docs/learning_closed_loop_report/07B_结构化外推与可信边界.md>) |
| **WP3 混合状态空间** | 四复合阶段从允许的初态自主推进。历史支线加入方向记忆和重启接口，状态维度扩至 515。已核验 118 个状态转移、32 段训练场、20 段场接口评价和未来标签扰动不变性。63 例接口分布已进一步核对，冷却阶段管路入口差异在全部工况非零，RMSE **0.010648 K**、最大 **0.016588 K**。第三循环 HRO 冷却阶段预测入口场误差已达到 SMA **1.374–1.460 K**、HTF **0.938–1.176 K**。只推理记忆重置使第三循环 SMA 场 RMSE 从 **1.600** 降至 **1.414 K**，但 HTF 场从 **0.775** 升至 **0.909 K**。 | 需要显式阶段重启映射、隐藏储能归属和独立端口能量契约。冷却阶段记录/请求差异应作为输入契约诊断单独报告，不能直接当作模型误差。入口场误差应在保留阶段语义的前提下单独优化。记忆路径应在同预算、分通道目标下重训确认。扩大可用于第三循环开发的独立历史工况，分状态块分析相分数、流体、重启以及误差传播。[状态—场审计](WP3_STATE_FIELD_CONTRACT.md) · [接口差异分布](../evidence/local_studies/wp3_interface_gaps_20261123/audit.json) · [入口一致性](HRO_FIELD_ENTRY_CONSISTENCY.md) · [记忆敏感性](HRO_MEMORY_SENSITIVITY.md) · [多步对照](MULTICYCLE_MULTISTEP.md) · [状态与场语义](HRO_RESEARCH_DESIGN.md) |
| **WP5 PINN 与参数反演** | 制造热方程现有噪声/位置敏感性筛查 12 次拟合，另有 60 次五种子描述性区间实验；从项目数据 3 工况 6 阶段重算的留出末段中，神经降阶节点模型 4/6 胜经典基线，平均 RMSE **0.00425/0.00522 K**。这些区间是优化器/噪声经验离散，项目数据率是观测 HTF 驱动下的局部有效率。 | 现有结果及其解释边界已完成归档；它不等于 SMA 参数可辨识性或完整材料标定。若后续取得目标材料参数的独立观测，可再开展可辨识参数化、实测噪声/测点敏感性及冻结末段验证。[反演方法记录](<../SciML/docs/learning_closed_loop_report/08_WP5_PINN逆问题.md>) |
| **WP6 不确定性** | 五成员集成与 13 工况校准已有结果。名义 90% 的六目标同时区间在记录的 13 个测试工况全覆盖，95% 的同一方法所需秩为 14，当前校准数无法给出有限区间。Parameter 1→Parameter 2 转移仍是描述性结果；HRO 原始集成 spread 的两倍覆盖率仅为状态 **0.222**、场 **0.535**，两案例校准后的 HRO conformal 在四个历史案例上为状态 **0.862**、场 **0.884**，且外半径带明显欠覆盖。独立校准、接受预测风险和 aleatoric 分解仍未建立。[WP6 证据就绪度](WP6_EVIDENCE_READINESS_20261203.md) · [核验记录](../evidence/local_studies/wp6_evidence_readiness_20261203_r6/verification.json) | 增加独立案例校准覆盖，分别报告区间宽度、覆盖率和接受预测后的风险。HRO 的经验误差收缩尺度保持为读出参数，与正式区间校准分开。无独立重复观测时保留噪声来源不可辨识的边界。历史 r1 manifest 中缺失/不匹配的二进制与哈希已记录，未在本轮原地修复。 |
| **WP6 主动学习与逆设计** | 归档池两轮揭示标签，预算 12→17→22，比较随机、不确定性与复合策略；9 个固定预算回放均揭示 22 个工况，校准工况未被查询，测试指标未用于采集，零物理求解器调用。复合策略改善部分标量目标但不存在普遍优越性。设计审计回放的归一化超体积增益为 **0.00725**，工程安全仍未认证。[WP6 证据就绪度](WP6_EVIDENCE_READINESS_20261203.md) · [多样性实验](ACQUISITION_DIVERSITY.md) · [候选回查](<../SciML/docs/learning_closed_loop_report/11_WP6_设计候选与归档回查.md>) | 先固定用途、主目标及支持域，补充独立校准与接受预测风险。工程约束的适用限值、未见候选的冻结求解器回验和安全判断需要后续证据。原稿的安全 Bayesian 优化与 MPC 尚属研究扩展。 |

### Grid and geometry boundary / 网格与几何边界

The existing FNO2D resolution record changes future full-field RMSE by **−0.22%** at 51 query points and **+0.20%** at 201 points relative to 101; HRO coordinate-query changes remain below 1% in aggregate across uniform and nonuniform 51-point queries, and the graph nonuniform-grid diagnostic changes by **−1.11%**. These are interpolation-based robustness checks using the recorded grid and historical cohort. They do not close independent mesh, geometry or thickness-ratio transfer. See [grid and geometry boundary](GRID_GEOMETRY_GENERALIZATION_20261203.md) and its [verification record](../evidence/local_studies/grid_geometry_generalization_20261203_r1/verification.json).

已有 FNO2D 分辨率记录相对 101 点查询在 51 点和 201 点时的未来全场 RMSE 变化分别为 **−0.22%** 和 **+0.20%**；HRO 在均匀与非均匀 51 点查询下的聚合变化均低于 1%，图算子非均匀网格诊断变化为 **−1.11%**。这些都是基于记录网格插值和历史工况的实现稳健性检查，不能闭合独立网格、几何或厚径比迁移。[网格与几何边界](GRID_GEOMETRY_GENERALIZATION_20261203.md) · [核验记录](../evidence/local_studies/grid_geometry_generalization_20261203_r1/verification.json)

### Latest low-cost HRO update / 最新低成本 HRO 更新

The report-facing material labels are now **Parameter 1** and **Parameter 2**;
archived case keys remain audit-only.  A zero-initialized cooling stage SMA expert
readout was screened for Parameter 1 with early/mid source distillation.  The
scale-0.10 branch passed the fixed-split, three-seed gates and reduced the
Parameter 1 late cooling stage SMA RMSE by **20.4%** (0.5325→0.4238 K).  State,
entry, HTF and Parameter 2 outputs were unchanged to replay precision.  This
is a local research candidate, not a default-model or public-release decision;
independent material/grid, energy-contract and long-horizon evidence remain
open.  See [the adapter report](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)
and the [complete evidence summary](../evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1/summary.json).

最新低成本 HRO 更新已将对外材料命名统一为 **Parameter 1**、**Parameter 2**，旧数据键只用于审计。
针对 Parameter 1 增加零初始化冷却阶段 SMA 专家读出头，并用早中段源模型蒸馏进行筛选。
强度 0.10 分支通过固定划分、三种子门禁，使 Parameter 1 冷却阶段 SMA 后段 RMSE 降低
**20.4%**（0.5325→0.4238 K）；状态、入口、HTF 与 Parameter 2 输出保持回放精度不变。
该分支只是本地研究候选，不改变默认模型或公开发布结论；独立材料/网格、能量契约和长时证据仍未闭合。
详见[适配器报告](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)与[完整证据包](../evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1/summary.json)。

The same parameter-specific readout screen was then run for Parameter 2.  The
scale-0.10 branch reduced late cooling stage SMA RMSE by **38.0%**
(1.3922→0.8630 K) and reduced Parameter 2 future-field RMSE by **5.3%**.
Parameter 1, HTF, state and entry outputs remained unchanged to replay
precision. Both scales passed the fixed-split, three-seed gates, and the
selected branch is recorded as a local research candidate alongside the
Parameter 1 candidate. See the [Parameter 2 evidence summary](../evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1/summary.json).

随后对 Parameter 2 运行了相同的参数专属读出筛选。强度 0.10 分支使冷却阶段 SMA 后段 RMSE 降低 **38.0%**（1.3922→0.8630 K），并使 Parameter 2 future 场 RMSE 降低 **5.3%**。Parameter 1、HTF、状态和入口输出在精确回放精度内保持不变。两个强度均通过固定划分、三种子门禁，选定分支与 Parameter 1 候选一并登记为本地研究候选。详见[Parameter 2 证据摘要](../evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1/summary.json)。

The time-gated HTF residual then completed a matched three-seed, 200-update
confirmation. On the fixed internal validation split, combined future-field
RMSE improved from **0.6936 K** for the protected-state Reference HRO to
**0.6887 K**, with HTF future-field RMSE improving from **0.7186 K** to
**0.7115 K**. The four-case post-selection replay improved Cycle 3 · Cooling stage HTF field
RMSE by **0.76%** but worsened Cycle 3 · Cooling stage SMA field RMSE by **0.87%**. It remains a
research branch for HTF propagation and is not promoted as the public default.
See [the confirmation report](HRO_TIME_GATED_RESIDUAL_CONFIRMATION_20261130.md)
and [the held-out audit](../evidence/local_studies/hro_time_residual_confirmation_postselection_20261130_r1/summary.json).

随后，时间门控 HTF 残差完成了同预算三种子、每种子 200 次更新的确认。在固定内部验证划分上，
合并后续场 RMSE 从状态保护 Reference HRO 的 **0.6936 K** 降至 **0.6887 K**，HTF 后续场 RMSE
从 **0.7186 K** 降至 **0.7115 K**。四工况选择后回放中，第三循环·冷却阶段 HTF 场 RMSE 改善
**0.76%**，SMA 场 RMSE 退步 **0.87%**。该分支保留为 HTF 传播研究，不晋级为公共默认方案。
详见[确认报告](HRO_TIME_GATED_RESIDUAL_CONFIRMATION_20261130.md)和[留出审计](../evidence/local_studies/hro_time_residual_confirmation_postselection_20261130_r1/summary.json)。

The selected Parameter 1 and Parameter 2 experts were then merged into one
joint readout checkpoint per seed.  Relative to the shared composite baseline,
late cooling stage SMA RMSE improved by **20.4%** for Parameter 1 and **38.0%** for
Parameter 2, with both gains present for all three seeds.  HTF, state and entry
outputs matched the source candidates to replay precision.  The merge required
exact shared-backbone equality and added zero training and solver calls.  It is
recorded as a fixed-split internal candidate in the [joint evidence summary](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)
and [adapter report](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md).

随后将已选定的 Parameter 1 和 Parameter 2 专家头合并为每个种子一个联合读出检查点。相对共享复合基线，Parameter 1 和 Parameter 2 的冷却阶段 SMA 后段 RMSE 分别改善 **20.4%** 和 **38.0%**，三个种子均成立。HTF、状态和入口输出与源候选在回放精度内一致。合并要求共享骨干逐项精确一致，新增训练和物理求解器调用均为 0。该结果作为固定划分的内部候选登记在[联合证据摘要](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json)和[适配器报告](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)中。

A subsequent Parameter 1 radial-window screen lowered its internal late-SMA proxy by 11.7% and 17.4% at the two tested strengths, but both branches failed seed-wise entry and cross-parameter protection gates. They remain negative controls and were not merged into the joint checkpoint. The N-dimensional material-feature contract now has a unit-verified three-parameter path, while current scientific evidence remains limited to the two archived parameter sets.

随后进行的 Parameter 1 径向窗口筛选在两个测试强度下使内部后段 SMA 代理误差分别下降 11.7% 和 17.4%，但两个分支都未通过逐种子入口和跨参数集保护门，因此保留为负面对照，没有合并到联合检查点。N 维材料特征接口现已通过三参数路径的单元契约测试，但当前科学证据仍仅覆盖两个归档参数集。

As a post-selection historical check, the joint readout was replayed on the
two archived three-cycle test cases.  Mean Cycle 3 · Cooling stage SMA field RMSE decreased by
**2.3%** for Parameter 1 and **5.9%** for Parameter 2.  The corresponding HTF
field RMSE was unchanged to numerical precision.  Seed-wise direction was not
uniform, so this remains diagnostic evidence rather than a new promotion gate.
See the [three-cycle audit](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json).

随后将联合读出放到归档的两个三循环测试工况上做选择后的历史核验。Cycle 3 · Cooling stage SMA 场 RMSE 的三种子均值中，Parameter 1 下降 **2.3%**，Parameter 2 下降 **5.9%**；对应 HTF 场 RMSE 在数值精度内保持不变。逐种子变化方向并不完全一致，因此该结果仍属于诊断证据，不新增晋级门。详见[三循环审计](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json)。

A follow-up historical replay now separates the ordinary continuation and the selected composite checkpoint by parameter group, stage, normalized time and radius. The arithmetic mean over non-entry time-radius windows changes from **1.0907 K** to **1.0688 K** (**−2.01%**); Parameter 2 improves **3.35%**, while Parameter 1 changes by only **−0.06%**. The largest localized regression is Parameter 1 Cycle 3 · Cooling stage SMA at late time and middle radius (**+12.27%**), and the largest improvement is Parameter 2 Cycle 3 · Heat-rejection stage SMA at late time and center radius (**−14.14%**). The result supports a targeted continuation study, not a universal checkpoint replacement. The [bilingual report](HRO_THIRD_CYCLE_CONTINUATION_COMPARISON_20261203.md) and [verified evidence](../evidence/local_studies/hro_third_cycle_continuation_20261203_r2/summary.json) are now part of the local status record.

后续历史回放进一步按参数组、阶段、归一化时间和径向位置，分开比较普通续接与复合检查点。非入口时间—径向窗口 RMSE 的算术均值从 **1.0907 K** 变为 **1.0688 K**（**−2.01%**）；Parameter 2 改善 **3.35%**，Parameter 1 变化仅为 **−0.06%**。最大局部退步是 Parameter 1 的 Cycle 3 · Cooling stage SMA 后段中间径向区域（**+12.27%**），最大改善是 Parameter 2 的 Cycle 3 · Heat-rejection stage SMA 后段中心径向区域（**−14.14%**）。该结果支持有针对性的续接研究，不支持用复合检查点全面替换默认方案。[双语报告](HRO_THIRD_CYCLE_CONTINUATION_COMPARISON_20261203.md)和[核验证据](../evidence/local_studies/hro_third_cycle_continuation_20261203_r2/summary.json)已纳入本地状态记录。

The next protected Parameter 1 cooling stage SMA screen tested auxiliary strengths
0.02 and 0.05 for 120 continuation updates across three seeds. The late-SMA
proxy improved by **6.72%** and **11.66%**, but both branches failed the
registered per-seed entry, material-future and Parameter 2 late-SMA protection
gates. The stronger branch also increased the Parameter 2 late-SMA proxy by
**0.97%** and HTF future error by **0.17%**. All nine checkpoints replayed
exactly, with zero physical-solver calls and no sealed test access. The result
is retained as a negative control; the state-protected reference remains the
default checkpoint. See the [bilingual screen report](HRO_PARAMETER1_COOLING_STAGE_SMA_PROTECTED_SCREEN_20261203.md)
and [verified evidence](../evidence/local_studies/hro_parameter1_stage4_sma_protected_20261203_r1/summary.json).

下一轮 Parameter 1 冷却阶段 SMA 保护筛选在三个种子上分别追加 120 次续接更新，
测试辅助强度 **0.02** 和 **0.05**。后段 SMA 代理分别改善 **6.72%** 和 **11.66%**，
但两个分支均未通过登记的逐种子入口门、材料后续场门和 Parameter 2 后段 SMA 保护门。
更强分支还使 Parameter 2 后段 SMA 代理增加 **0.97%**，HTF 后续场误差增加 **0.17%**。
9 个检查点均精确重放，物理求解器调用为 0，也未打开封存测试工况。该结果作为负面对照
保留，状态保护参考继续是默认检查点。详见[双语筛选报告](HRO_PARAMETER1_COOLING_STAGE_SMA_PROTECTED_SCREEN_20261203.md)
和[核验证据](../evidence/local_studies/hro_parameter1_stage4_sma_protected_20261203_r1/summary.json)。

原始方案的热力学约束、滞回感知和多保真算子是长期目标。已做的制造热方程消融、硬初值、相分数投影和预测温度回放各覆盖一部分。真正的场到性能读出仍需独立端口温度、流量、机械功、储能和重启项。HRO 的现有热响应改善了放热阶段均温，完整状态—场末端耦合能否有效仍要单独验证。[能量信息审查](<../SciML/docs/learning_closed_loop_report/07A1_温度场到能量的读出契约.md>) · [物理损失消融](<../SciML/docs/learning_closed_loop_report/07A2_物理损失的实现与消融.md>)

## 两项现有数据核验

**可复用的归档规模。** 旧全场开发档案的 229 条运行记录中，212 条符合各自归档逐例门限，对应 200 个不同的注册工况、226 条循环记录。对这 226 条循环核验了 452 个加载/卸载段的 50×51 力热通道，以及 452 个换热段的 50×101 SMA/HTF 温度。当前 63 例也含相同形状的字段。核验覆盖四套归档的 28 个已登记产物哈希和 HDF5 字段形状。旧版工程门限通过，原 WP2–WP4 的联合科研门限仍未通过。逐例标签、档案门限和模型科学门限应分别引用。[可复查清单](../evidence/project_corpus_audit_20261121.json)

历史开发档案和当前 63 例有 **54 个完全相同的注册条件 ID**，物理实现指纹不同。已核验性能、时空场、能量和运行配置。两版首循环加载压力、位移、挠度、温度、相分数和加载功逐点一致。冷却阶段流体场的配对 RMS 差异最大为 1.044 K，完整循环标签应保留版本来源。历史开发与 HRO 多循环归档采用相同物理指纹、不同导出指纹，且无共同条件 ID。历史开发归档另含 10 个两循环和 2 个三循环记录，可以先核验状态接口和使用历史，再决定是否纳入探索性多循环开发。历史 Confirm50 的 12 个条件在其 Temporal12 中重复，跨表留出须按条件锁定。 [配对证据](LOADING_FIELD_STUDY.md#matched-solver-archives--同工况版本对照) · [归档核验](../evidence/project_corpus_audit_20261121.json) · [HRO 数据来源](../data/historical12_state.json)

**Fourier 网格敏感性。** 用三个原始种子回放 DeepONet 和 Fourier，并重建训练集四模态 POD/Ridge。在相同 13 个历史工况的 26 个换热段上，对 26、50、51、101、201 个空间查询点做比较。所有结果映回原生 101 点后与真值计算未来场误差，另用“原生预测插值往返”区分网格算子效应与插值效应。查询点首帧逐元素匹配，常量和正弦谱重建也通过数值检查。[跨网格结果](../evidence/operator_resolution_audit_20261121.json)

| 101 点原生评价，RMSE / K | 放热阶段 SMA | 放热阶段 HTF | 冷却阶段 SMA | 冷却阶段 HTF |
|---|---:|---:|---:|---:|
| DeepONet（三种子均值） | 0.570 | 0.826 | 0.603 | 0.572 |
| 空间 Fourier（三种子均值） | 0.753 | 1.598 | **0.415** | 0.833 |
| POD/Ridge（确定性） | **0.501** | **0.300** | 0.438 | **0.258** |

将 Fourier 从 101 点改为 201 点时，冷却阶段 SMA RMSE 为 0.415→0.423 K，放热阶段 HTF 为 1.598→1.599 K。26 点 Fourier 重新查询与原生输出插值控制的差异约为 0.138 K（各场未来部分汇总后取种子均值）。这次补齐了现有数值网格上的 C2 对照，新的物理网格真值仍缺。两项审查的物理仿真调用均为 0，跨网格计算约 4.86 秒，复用了保存的神经权重。

## 扩展任务和依赖顺序

第 14 章的高阶题可以直接接上当前结果。[扩展规格](<../SciML/docs/learning_closed_loop_report/14_分级练习与独立扩展.md>)

| 扩展 | 当前状态 |
|---|---|
| C1 多步训练与第三循环漂移 | 已做匹配预算对照及 HRO 后续优化。[复合候选终端记忆审计](../evidence/local_studies/hro_composite_terminal_profile_20261127_r4/summary.json)按首循环 4 状态、后续循环 5 状态读取 cooling stage 终端记忆。三种子保持有限、相分数有界并能在第 6 循环精确重启，终端记忆从 5.25 增至 7.75，增长比 **0.477 ± 0.052**。长期物理精度仍待独立真值。 |
| C2 Fourier 跨分辨率 | 已做五种查询网格在同一数值真值上的对照，并对 FNO2D 完成 51/101/201 点均匀网格诊断。独立求解网格与完整二维算子的物理迁移比较仍待做。 |
| C3 主动选样多样性 | 已有三种子、四策略、相同预算的离线结果。下一步固定主目标后验证选样收益。 |
| C4 材料迁移 | 已审计类别留出的退化。仍需比较仅类别、物性输入及少量适配，真正未见材料需要独立覆盖。 |
| C5 场到能量与实验标定 | 已查明输出信息缺口，并在制造问题及局部热节点上验证部分算法。全系统积分与实验标定未完成。 |

1. **固定数据契约与分组。** 54 对跨版本差异已记录。首循环加载基准采用单一来源，跨归档重复工况按条件 ID 归组。未来增加训练范围时登记阶段、可用输入、物理指纹与每例质量标志。
2. **以固定基准推进加载和换热算子。** 加载基准已覆盖持久性、POD/Ridge、坐标 MLP、DeepONet 和径向 Fourier。有界重建已消除相分数越界，材料条件拟合的主要改善来自 Parameter 1。后续分材料评价近饱和时刻和力学外缘约束。换热结果同时报告观测入口和预测入口，按阶段、材料、尺寸、协议出表。
3. **再提升自主循环和物理耦合。** 先验证额外历史轨迹的状态对齐，再用固定预算拆分 HRO 的记忆、模态解码与读出贡献。以每循环稳定性和逐状态块指标判断收益。明确边界归属并能独立核算能量之后，再训练真实物理一致性项。局部反演和可靠性评估可使用既有数据单独推进。
4. **具备可信预测后再扩展设计。** 先确定一个主要性能目标和容许风险，复用归档验证选样。若历史数据无法支持独立材料/厚径比、长循环或新设计回验，针对缺失的维度提出最小数据增量与预算，由项目负责人批准后再计算。

可用现有档案继续核验加载约束和预测初态下的换热误差。向公开发布推进时，还需在干净环境检查安装和推理、验收场浏览器并核实代码、数据、图像和权重的授权。 [发布规范](PUBLIC_RELEASE_CHECKLIST.md)

## 核验入口

双路径审查需要工作站上的封存求解器数据，从本仓库根运行并使用新输出目录。

```bash
python -m tools.audit_project_corpora --solver-repo ../../gx101r1
mkdir run-output-resolution-audit
python -m examples.operator_resolution_audit --dataset ../../gx101r1/SciML/datasets/v12-learning-existing63-20260910 --output run-output-resolution-audit/summary.json
```

原始 Word 参考稿、早期 Markdown 规划、正式工作包参考报告与学习终审的 SHA-256 如下，便于核对所引用版本。

| 来源 | SHA-256 |
|---|---|
| 最早 Word 参考稿 | `bc3d0496f4e8a6278aaf091e6657dcde6c6582cad892e611681efa302f2eb7b1` |
| 早期 Markdown 规划 | `1a76e61525b6825ab248ea999dfaf76fd03a232385437c8629cbb4ba91a3b1a6` |
| 正式工作包参考报告 | `a2593a4af5215b0b05118a861b90a82f54e07176ca439e80383e41865e32d92d` |
| 原学习终审摘要 | `f0c6c599a0c868eb1104be9507027ec4ed823fc18181e7ea899614d160c43209` |
