# WP2 scalar reliability audit / WP2 标量可靠性审计

The adjacent archived WP2 design-law benchmark is complete as a **static design-law subtask**. This audit verifies its provenance and reorganizes the four published holdout schemes for the current evidence chain. It does not promote the subtask into a full-cycle performance surrogate. / 相邻归档中的 WP2 设计规律标量基准已经完成，范围是**静态设计规律子任务**。本审计核对来源并重新整理四种已发布留出方案，纳入当前证据链。它不把该子任务升级为完整循环性能代理。

## Scope and integrity / 范围与完整性

The source run contains 1,176 raw metric rows and 392 seed-aggregated rows. All four schemes are present, and the resume checkpoint lists every scheme as completed. The source code, configuration, scalar data, split manifest and provenance hashes match the archived run. No fitting or solver call was made by this audit. / 来源运行包含 1,176 条原始指标记录和 392 条种子聚合记录。四种切分均存在，恢复检查点列出全部已完成方案。来源代码、配置、标量数据、切分清单和来源哈希均与归档运行一致。本审计没有重新拟合模型，也没有调用求解器。 [Audit record / 审计记录](../evidence/local_studies/wp2_scalar_reliability_20261123/audit.json)

## Full-cycle scalar contract / 完整循环标量契约

The separate 63-case full-cycle snapshot has 37 training, 13 calibration and 13 test cases. Its archived neural and classical comparisons predict five targets: $Q_{cool}$, $W_{pump}$, COP, SCP and maximum temperature span. The snapshot also stores $W_{total, COP}$ as an auxiliary target. The audit reconciles all three archived seed reports with the saved aggregate summary and checks the complete finite-value and unique-case contract. [Full-cycle contract audit / 完整循环契约审计](../evidence/local_studies/wp2_full_cycle_scalar_20261123/audit.json)

独立的 63 例完整循环快照包含 37 个训练、13 个校准和 13 个测试工况。归档神经模型与经典模型比较预测五个目标：$Q_{cool}$、$W_{pump}$、COP、SCP 和最大温差。快照另保存 $W_{total, COP}$ 辅助目标。审计已将三个归档种子报告与保存的聚合摘要逐项核对，并检查有限值及工况唯一性契约。[完整循环契约审计](../evidence/local_studies/wp2_full_cycle_scalar_20261123/audit.json)

The saved identity is exact at the recorded precision, with maximum residuals of 0 for COP minus $Q_{cool}/W_{total,COP}$ and $3.55\times10^{-15}$ J for the reverse expression. The model target contract does not include a linked failure label, independent environment heat, internal-pipe-fluid heat or an independently defined work boundary. This closes the archived scalar schema and arithmetic audit while preserving the reliability and energy-closure limits.

记录的恒等关系在保存精度下成立，COP 减去 $Q_{cool}/W_{total,COP}$ 的最大残差为 0，反向表达式的最大残差为 $3.55\times10^{-15}$ J。模型目标契约没有绑定失败标签、独立环境热、管内流体热量或独立定义的功边界。该结果完成了归档标量的模式与算术审计，同时保留可靠性和能量闭合边界。

| Scheme / 方案 | Train | Validation | Test |
|---|---:|---:|---:|
| IID | 2,893 | 365 | 326 |
| Geometry holdout / 几何留出 | 2,659 | 308 | 617 |
| Material holdout / 材料留出 | 1,649 | 208 | 1,727 |
| Combined OOD holdout / 组合外推留出 | 2,977 | 159 | 448 |

The six regression targets are latent heat, loading work, the heat-to-work ratio, mean phase fraction, maximum deflection and maximum stress. The classification target is design validity. Preprocessing and balanced classifier weights are fitted on each training role. / 六个回归目标为潜热、加载功、热功比、平均相分数、最大挠度和最大应力。分类目标为设计有效性。预处理和分类器平衡权重均在各方案训练分区内拟合。

## Held-out regression / 留出回归

The table reports the lowest recorded test RMSE among the archived model families for each scheme and target. It is a descriptive comparison of the fixed archive. / 下表报告每种方案和目标在归档模型族中记录到的最低测试 RMSE，属于固定归档的描述性比较。

| Scheme / 方案 | Latent heat | Loading work | Heat/work ratio | Mean phase | Max deflection | Max stress |
|---|---:|---:|---:|---:|---:|---:|
| IID | 38.96 | 9.49 | 0.398 | 0.0488 | 0.572 | 19.18 |
| Geometry holdout | 741.36 | 194.55 | 0.843 | 0.335 | 5.205 | 160.35 |
| Material holdout | 147.89 | 16.90 | 0.874 | 0.167 | 1.109 | 28.52 |
| Combined OOD holdout | 274.23 | 36.99 | 0.541 | 0.112 | 1.722 | 33.93 |

Geometry holdout is the most difficult regression shift for latent heat, loading work and stress. Material holdout produces a large ratio error and a mean-phase RMSE of 0.167. The combined OOD scheme retains useful ranking for several targets, while its errors remain materially larger than IID. These results establish a structured reliability boundary for the static scalar subtask. / 几何留出对潜热、加载功和应力的回归退化最明显。材料留出下热功比误差较大，平均相分数 RMSE 为 0.167。组合外推方案对若干目标仍有排序能力，但误差明显高于 IID。这些结果为静态标量子任务建立了结构化可靠性边界。

The full target-by-scheme table and the linear Ridge reference are available as [best-model CSV / 最优模型表](../evidence/local_studies/wp2_scalar_reliability_20261123/regression_best_test.csv), [Ridge CSV / Ridge 对照](../evidence/local_studies/wp2_scalar_reliability_20261123/regression_ridge_test.csv) and [shift table / 外推变化表](../evidence/local_studies/wp2_scalar_reliability_20261123/distribution_shift.csv). No single model is declared a universal deployment choice from these test scores.

## Invalid-design detection / 无效设计识别

The invalid class is the minority class. Its test prevalence is 8.17% for IID, 3.59% for geometry holdout, 10.05% for material holdout and 6.67% for combined OOD. The best recorded invalid-class AUPRC is 0.744, 0.714, 0.532 and 0.772 respectively. / 无效设计属于少数类。其测试比例在 IID、几何留出、材料留出和组合外推中分别为 8.17%、3.59%、10.05% 和 6.67%。记录到的无效类最高 AUPRC 分别为 0.744、0.714、0.532 和 0.772。

Material holdout is the weakest invalid-design ranking condition. The archive reports balanced accuracy, Brier score, NLL and ECE on uncalibrated probabilities. These are reliability diagnostics for the recorded cohort. They do not provide a calibrated acceptance probability for new designs. / 材料留出是无效设计排序最弱的条件。归档同时记录平衡准确率、Brier、NLL 和 ECE，这些指标针对未校准概率，仅用于当前工况群的可靠性诊断，不构成新设计的校准接受概率。

## Claim boundary / 结论边界

Dataset v1.0 omits $V^*$, cycle frequency, exchange time and the complete port-level energy terms. The static design-law subtask therefore remains separate from the 63-case full-cycle scalar archive. The full-cycle scalar contract is now reconciled, while independent failure-label reliability, new-design confirmation and complete energy closure remain open. / 数据集 v1.0 缺少 $V^*$、循环频率、换热时间以及完整端口级能量项。因此静态设计规律子任务仍与 63 例完整循环标量归档分开。完整循环标量契约现已核对，但独立失败标签可靠性、新设计确认和完整能量闭合仍未完成。

The audit can be replayed from the repository root when the adjacent source archive is available.

```bash
python -m examples.audit_wp2_scalar_evidence \
  --solver-repo ../../gx101r1 \
  --output run-output-wp2-scalar-reliability
```

The 63-case contract audit uses only the curated scalar snapshot and archived reports.

63 例契约审计只使用整理后的标量快照和归档报告。

```bash
python -m examples.audit_wp2_full_cycle_scalar_contract \
  --output run-output-wp2-full-cycle-contract
```

## Scalar-to-export binding / 标量到导出绑定

A separate read-only join matches all 63 scalar rows to the archived case index and HDF5 performance records. It checks seven input features, six scalar targets, 126 exchange stages and the ten required stage-level energy fields. The arithmetic and export binding are complete for the archived cohort. Failure labels, independent energy semantics and new-design reliability remain open. See [WP2 scalar export join](WP2_SCALAR_EXPORT_JOIN.md) and its [audit record](../evidence/local_studies/wp2_scalar_export_join_20261124/audit.json).

独立只读关联将 63 行标量数据全部匹配到归档 case index 和 HDF5 性能记录，检查 7 个输入特征、6 个标量目标、126 个换热阶段以及 10 个必需阶段能量字段。归档工况的算术和导出绑定已经闭合，但失败标签、独立能量语义和新设计可靠性仍开放。详见 [WP2 标量导出关联](WP2_SCALAR_EXPORT_JOIN.md) 及其[审计记录](../evidence/local_studies/wp2_scalar_export_join_20261124/audit.json)。

## Failure-label reconciliation / 失败标签对账

The 63-case scalar snapshot now has a complete case-level status reconciliation. Fifty-seven rows match the current paper220 case index with exact radius, thickness, pressure, flush-ratio and exchange-duration features. The remaining six IDs match the predeclared attrition ledger. The resulting label set contains **54 physics-valid cases** and **9 invalid cases**. The invalid group contains three case-index physics-gate failures, three terminal execution-domain failures and three completed non-exportable negatives. Eight invalid rows are in the training split and one is in the test split.

63 例标量快照现已完成工况级状态对账。57 行与当前 paper220 case index 精确匹配，半径、厚度、压力、冲洗比例和换热时长全部一致。剩余 6 个工况 ID 与预先登记的 attrition ledger 一一匹配。最终标签包含 **54 个 physics-valid 工况**和 **9 个无效工况**。无效组由 3 个 case index 物理门失败、3 个终止执行域失败和 3 个已完成但不可导出的负例组成。8 个无效工况位于训练划分，1 个位于测试划分。

The historical target rows are preserved for traceability. They are excluded from physics-valid performance claims, and this audit does not rewrite the snapshot or retrain the scalar model. A leakage-safe training policy for valid-only surrogate claims remains open. The reconciliation evidence is [audit.json](../evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json).

历史目标行保留用于追溯。它们不得用于 physics-valid 性能结论，本审计没有改写快照，也没有重新训练标量模型。面向 valid-only 代理的无泄漏训练策略仍待完成。标签对账证据见 [audit.json](../evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json)。

## Valid-subset training comparison / 有效子集训练对比

A fixed-budget three-seed comparison tested the existing three-member MLP ensemble with all 37 training rows and with only the 29 reconciled physics-valid rows. Evaluation used the 12 valid cases in the historical test split. The valid-only policy reduced mean RMSE for COP by **23.0%**, SCP by **18.2%** and maximum temperature span by **6.2%**, while increasing Qcool by **14.8%**, pump work by **29.4%** and total COP work by **18.5%**. No policy is promoted because the target trade-off is mixed and the comparison is limited to the historical snapshot.

固定预算的 3 种子对比使用现有三成员 MLP 集成，分别训练全部 37 行训练数据和仅包含 29 个 physics-valid 工况的训练数据。评价只使用历史测试划分中的 12 个有效工况。有效子集方案使 COP RMSE 降低 **23.0%**、SCP 降低 **18.2%**、最大温差降低 **6.2%**，但 Qcool 增加 **14.8%**、泵功增加 **29.4%**、COP 总功增加 **18.5%**。由于目标之间存在取舍，且对比仅基于历史快照，当前不提升任何一种策略为默认方案。

The comparison is recorded in [summary.json](../evidence/local_studies/wp2_valid_subset_training_20261125/summary.json). It used six new learning-only fits and zero solver calls.

对比结果记录在 [summary.json](../evidence/local_studies/wp2_valid_subset_training_20261125/summary.json)。该实验使用 6 次新的纯学习拟合，没有调用求解器。

## Parameter-group-stratified OOF within the train role / 训练角色内按参数组分层 OOF

A follow-up kept the historical calibration and test roles untouched and used only the original 37 training cases. The reconciled labels contain 29 valid cases (25 Parameter 1, 4 Parameter 2) and 8 invalid cases in this role. Four fixed folds each hold out one valid Parameter 2 case and six or seven valid Parameter 1 cases. Every valid training-role case is scored once; invalid cases are never scored. Each fold compares two policies: fit on all available training-role rows, including the eight invalid records, or fit on valid records only. Both policies use the same three-member MLP ensemble (7 → 32 → 32 → 6, SiLU, 300 epochs, AdamW, three seeds) and a standardized Ridge baseline with $\alpha=1$. Input and target scaling are fitted within each fold and policy. The first five columns are the formal WP2 targets; the algebraically related total-work target is retained only as an auxiliary output.

| Formal target | All-row MLP RMSE | Valid-only MLP RMSE | All-row Ridge RMSE | Valid-only Ridge RMSE |
|---|---:|---:|---:|---:|
| $Q_{cool}$ (J) | 0.516 ± 0.085 | 0.619 ± 0.105 | 0.866 | 0.901 |
| $W_{pump}$ (J) | 1.41×10⁻⁴ ± 0.19×10⁻⁴ | 1.91×10⁻⁴ ± 0.21×10⁻⁴ | 1.71×10⁻⁴ | 1.65×10⁻⁴ |
| COP | 0.0500 ± 0.0020 | 0.1053 ± 0.0081 | 0.1021 | 0.0960 |
| SCP (W/kg) | 27.81 ± 1.91 | 45.86 ± 2.99 | 54.72 | 59.10 |
| Maximum temperature span (K) | 0.0688 ± 0.0108 | 0.0816 ± 0.0193 | 0.1124 | 0.1197 |

MLP entries are mean ± sample standard deviation across the three seeds; this is seed variation, not a confidence interval across designs. The all-row MLP has lower pooled RMSE than Ridge for all five formal targets. The valid-only MLP improves over Ridge on cooling capacity, SCP and temperature span, but not on pump work or COP. Its pooled RMSE is higher than the all-row MLP on all five targets. That difference is confounded: the all-row policy has eight more training records in every fold, and those records are precisely the invalid cases. This screen therefore does not identify whether the change comes from sample count or label quality, and it does not promote either policy. The four Parameter 2 validation cases are too few to establish material transfer.

The run completed 24 neural fits in 14.72 seconds, with zero solver calls. Checkpoint replay was exact for all 24 fits, and an independent pass recomputed the Ridge and train-mean predictions and all reported metrics. The historical calibration and test cases were not used. See the [protocol](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/protocol.json), [summary](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/summary.json), [verification](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/verification.json) and [training entry point](../examples/wp2_parameter_stratified_scalar_cv.py).

后续对照保留了历史校准集和测试集，只使用原训练角色中的 37 个工况。标签对账显示，该角色包含 29 个有效工况（Parameter 1 为 25 个，Parameter 2 为 4 个）和 8 个无效工况。四个固定折每次留出一个有效 Parameter 2 工况和 6–7 个有效 Parameter 1 工况，所有有效训练角色工况均恰好评分一次，无效工况不参与评分。每折对比两种策略：使用该折全部可用训练记录（包括 8 条无效记录），或仅使用有效记录。两种策略均采用相同的三成员 MLP 集成（7 → 32 → 32 → 6、SiLU、300 轮、AdamW、三个种子），并与标准化 Ridge（$\alpha=1$）对比。输入和目标的标准化参数在每个折、每种策略的训练子集中单独拟合。前五列是 WP2 正式目标；与 COP 代数相关的总功目标只作为辅助输出保留。

表中 MLP 数值为三个种子的均值 ± 样本标准差；该标准差表示种子差异，不是工况总体置信区间。全记录 MLP 的五个正式目标汇总 RMSE 均低于 Ridge。有效记录 MLP 在制冷量、SCP 和最大温差上优于 Ridge，但在泵功和 COP 上没有超过 Ridge。有效记录 MLP 的五项汇总 RMSE 均高于全记录 MLP。这个差异存在混杂：每折全记录策略比有效记录策略多 8 个训练样本，而多出的正是无效工况。因此该筛选无法区分样本数量和标签质量的影响，也不据此晋升任何策略。Parameter 2 的验证样本只有 4 个，不足以证明材料迁移。

本轮在 14.72 秒内完成 24 次神经拟合，物理求解器调用为零。24 个检查点回放均精确；独立复核重新计算了 Ridge、训练均值预测及全部指标。历史校准集和测试集均未使用。详见[协议](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/protocol.json)、[结果摘要](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/summary.json)、[核验记录](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/verification.json)和[训练入口](../examples/wp2_parameter_stratified_scalar_cv.py)。

## Equal-size row-status replacement screen / 等样本量记录状态替换筛选

To control the eight-record training-size difference in the preceding comparison, this screen kept the same four folds and the same 29 valid training-role OOF cases. In each fold, it replaced six Parameter 1 and two Parameter 2 valid training rows with all eight records reconciled as non-valid, preserving both the valid-only reference's training count and parameter-group counts. The eight rows comprise three physics-gate failures, two execution-domain failures and three completed but non-exportable negatives. Their six archived target values were finite and were used as stored, without relabeling. Three subset draws and three model seeds per fold produced 36 fits using the same three-member MLP, 300 epochs and fold-local scalers. Calibration and test roles were not used for fitting or scoring; no physical solver was run.

| Formal target | Valid-only reference RMSE | Matched replacement RMSE | Change |
|---|---:|---:|---:|
| Cooling capacity, $Q_{cool}$ (J) | 0.6195 ± 0.1053 | 0.9315 ± 0.1418 | +50.4% |
| Pump work, $W_{pump}$ (J) | $(1.909 ± 0.207)\times10^{-4}$ | $(1.673 ± 0.226)\times10^{-4}$ | −12.3% |
| COP | 0.1053 ± 0.0081 | 0.1331 ± 0.0181 | +26.4% |
| SCP (W/kg) | 45.86 ± 2.99 | 53.81 ± 12.10 | +17.3% |
| Maximum temperature span (K) | 0.08164 ± 0.01931 | 0.07361 ± 0.01190 | −9.8% |

RMSE is pooled over the 29 valid OOF cases. The reported spreads are descriptive: the matched result varies over nine seed-by-subset runs, while the reference varies over three model seeds, so they are not confidence intervals and should not be compared as if they had the same sampling basis. Parameter 1 RMSE increased for all five formal targets. For Parameter 2, cooling-capacity, COP and SCP RMSE increased, while pump-work and temperature-span RMSE decreased; this subgroup contains only four OOF cases and is exploratory. The auxiliary total-work target is retained in the saved evidence but excluded from the formal-target comparison.

At equal training size, replacing valid rows with this heterogeneous set of non-valid rows worsened three pooled targets and improved two. The earlier all-row versus valid-only result therefore remains confounded: this screen measures replacement at fixed size, but cannot attribute the earlier difference among added sample count, target content and their interaction. Neither training policy is promoted. This is not an estimate of new-design validity or independent failure-model reliability. See the [protocol](../evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1/protocol.json), [OOF results](../evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1/summary.json), [verification](../evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1/verification.json) and [screen script](../examples/wp2_invalid_row_matched_n.py).

为控制前一项对比中 8 条训练记录造成的样本量差异，本筛选沿用相同的四折和 29 个有效训练角色 OOF 工况。每折以全部 8 条对账为非有效的记录替换 6 条 Parameter 1 和 2 条 Parameter 2 有效训练记录，因此训练总量及参数组数量均与有效记录基准一致。8 条记录包括 3 条物理门失败、2 条执行域失败和 3 条已完成但不可导出的负例；其六个归档目标值均为有限值，并按原值用于训练，没有重标记。每折使用 3 个子样本抽取和 3 个模型种子，共完成 36 次拟合；模型仍为相同的三成员 MLP、300 轮训练及折内标准化。校准和测试角色未用于拟合或评分，也没有运行物理求解器。

| 正式目标 | 仅有效记录 RMSE | 等样本量替换 RMSE | 变化 |
|---|---:|---:|---:|
| 制冷量 $Q_{cool}$ (J) | 0.6195 ± 0.1053 | 0.9315 ± 0.1418 | +50.4% |
| 泵功 $W_{pump}$ (J) | $(1.909 ± 0.207)\times10^{-4}$ | $(1.673 ± 0.226)\times10^{-4}$ | −12.3% |
| COP | 0.1053 ± 0.0081 | 0.1331 ± 0.0181 | +26.4% |
| SCP (W/kg) | 45.86 ± 2.99 | 53.81 ± 12.10 | +17.3% |
| 最大温差 (K) | 0.08164 ± 0.01931 | 0.07361 ± 0.01190 | −9.8% |

RMSE 汇总于 29 个有效 OOF 工况。表中离散度仅作描述：替换方案跨 9 个“种子 × 子样本”运行计算，基准跨 3 个模型种子计算，两者不是置信区间，抽样基础也不同，不应视作同口径统计量比较。Parameter 1 的五个正式目标 RMSE 均升高。Parameter 2 的制冷量、COP 和 SCP RMSE 升高，泵功和最大温差 RMSE 降低；但该组仅有 4 个 OOF 工况，结果只作探索性观察。辅助总功目标保留在证据文件中，不纳入正式目标比较。

在训练量相同的条件下，以这组异质非有效记录替换有效记录后，汇总的五个目标中三项误差增大、两项减小。因此，前一项“全记录”与“仅有效记录”对比仍受样本量混杂影响：本筛选衡量固定样本量下的记录替换，但无法把先前差异归因于新增样本数量、目标值内容或二者的相互作用。目前不提升任何训练策略为默认方案。本结果不代表新设计有效性，也不能建立独立失败模型可靠性。详见[实验协议](../evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1/protocol.json)、[OOF 结果](../evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1/summary.json)、[核验记录](../evidence/local_studies/wp2_invalid_row_matched_n_20261201_r1/verification.json)和[筛选脚本](../examples/wp2_invalid_row_matched_n.py)。

## Case-level attribution for the equal-size replacement screen / 等样本量替换筛选的逐工况归因

A read-only attribution rebuilt each scored case's MSE from the saved four-fold OOF predictions. It confirmed the same 29 valid training-role cases, truth values, parameter-group assignments and folds in both policies. No calibration or test cases were scored, and the audit made no new training or physical-solver calls. The table counts cases whose MSE increased or decreased under matched-size replacement; the pooled direction is based on the mean case-level MSE difference across all 29 cases.

| Formal target | Parameter 1 higher / lower (n=25) | Parameter 2 higher / lower (n=4) | Pooled MSE direction |
|---|---:|---:|---|
| Cooling capacity, $Q_{cool}$ | 18 / 7 | 2 / 2 | Increased |
| Pump work, $W_{pump}$ | 16 / 9 | 1 / 3 | Decreased |
| COP | 17 / 8 | 2 / 2 | Increased |
| SCP | 16 / 9 | 3 / 1 | Increased |
| Maximum temperature span | 17 / 8 | 2 / 2 | Decreased |

The mean case-level MSE increased for Parameter 1 on all five targets. For Parameter 2 it increased for cooling capacity, COP and SCP, and decreased for pump work and temperature span; this four-case subgroup is exploratory. Several of the largest positive pooled contributions for cooling capacity and SCP came from Parameter 2 cases, while other cases in that group contributed in the opposite direction. The detailed CSV preserves the case IDs and signed contributions. This localizes the aggregate change but does not explain its physical or algorithmic cause.

The valid-only reference averages three model seeds, whereas the replacement policy averages nine subset-by-seed runs. The row counts above are descriptive and do not provide matched run-level uncertainty or confidence intervals. The analysis does not establish new-design performance or independent failure-label reliability. See the [case-level attribution protocol](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/protocol.json), [summary](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/summary.json), [verification](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/verification.json), [per-case CSV](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/per_case_attribution.csv) and [audit script](../examples/audit_wp2_matched_row_attribution.py).

只读归因审计依据已保存的四折 OOF 预测，逐工况重算 MSE。两种策略的 29 个有效训练角色工况、真实值、参数组和折号均核对一致；未评分校准集或测试集，也没有新增训练或物理求解器调用。下表统计等样本量替换后各工况误差升高或降低的数量；汇总方向按全部 29 个工况的平均逐例 MSE 差确定。

| 正式目标 | Parameter 1 升高 / 降低（n=25） | Parameter 2 升高 / 降低（n=4） | 汇总 MSE 方向 |
|---|---:|---:|---|
| 制冷量 $Q_{cool}$ | 18 / 7 | 2 / 2 | 升高 |
| 泵功 $W_{pump}$ | 16 / 9 | 1 / 3 | 降低 |
| COP | 17 / 8 | 2 / 2 | 升高 |
| SCP | 16 / 9 | 3 / 1 | 升高 |
| 最大温差 | 17 / 8 | 2 / 2 | 降低 |

Parameter 1 的五项目标平均逐例 MSE 均升高。Parameter 2 的制冷量、COP 和 SCP 平均 MSE 升高，泵功和最大温差平均 MSE 降低；但该组只有四例，只作探索性描述。制冷量和 SCP 的若干最大正向汇总贡献来自 Parameter 2 工况，同时该组也有误差向相反方向变化的工况。逐例 CSV 保留了工况 ID 和有符号贡献。该结果定位了汇总差异由哪些工况贡献，但不能解释其物理或算法成因。

仅有效记录基准汇总三个模型种子，替换方案汇总九个“子样本 × 种子”运行。上述数量为描述性统计，不提供运行级匹配不确定度或置信区间；该分析也不能证明新设计性能或独立失败标签可靠性。详见[逐工况归因协议](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/protocol.json)、[结果摘要](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/summary.json)、[核验记录](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/verification.json)、[逐工况 CSV](../evidence/local_studies/wp2_matched_row_case_attribution_20261202_r1/per_case_attribution.csv)和[审计脚本](../examples/audit_wp2_matched_row_attribution.py)。

## Algebraic COP postprocessing diagnostic / COP 代数后处理诊断

The saved OOF predictions also permit a low-cost check of an algebraic postprocessing rule: replace the direct COP output by predicted $Q_{cool}$ divided by predicted $W_{total,COP}$. This enforces the archived identity on the prediction, but it is not a constrained training method. On the 29 valid training-role OOF cases, the ratio was worse than the direct COP output for all three seeds under the all-row policy (mean RMSE **0.0978** versus **0.0500**, a **95.5%** increase) and for all three seeds under the valid-only policy (mean RMSE **0.1208** versus **0.1053**, a **14.7%** increase). Parameter 1 showed the same direction for every seed. Parameter 2 is exploratory: the ratio was worse for three of three all-row seeds and two of three valid-only seeds.

The conclusion is therefore to retain direct COP prediction for the current scalar baseline and treat the ratio rule as a negative postprocessing control. A future identity-aware model would need a training-time constraint or a jointly parameterized positive denominator; this audit does not test either option. The deterministic r2 bundle contains 174 unique case–policy–seed rows and preserves the r1 export defect as a superseded audit trail. See the [protocol](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/protocol.json), [summary](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/summary.json), [verification](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/verification.json), [per-case CSV](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/per_case_predictions.csv) and [audit script](../examples/audit_wp2_cop_ratio_postprocessing.py).

已保存的 OOF 预测还支持一个低成本代数后处理诊断：用预测的 $Q_{cool}$ 除以预测的 $W_{total,COP}$，替换网络直接输出的 COP。该规则可以让预测值满足归档恒等关系，但它不是带约束训练。在 29 个有效训练角色 OOF 工况上，全记录策略的三个种子中该比值后处理均劣于直接 COP 输出（平均 RMSE **0.0978** 对 **0.0500**，误差增加 **95.5%**）；仅有效记录策略的三个种子也均劣于直接输出（平均 RMSE **0.1208** 对 **0.1053**，误差增加 **14.7%**）。Parameter 1 的每个种子均为同一方向。Parameter 2 仅作探索性观察：全记录策略三个种子均退步，仅有效记录策略三个种子中两个退步。

因此当前标量基线保留直接 COP 预测，并将比值规则作为负面后处理对照。若后续要实现恒等关系感知模型，需要在训练阶段加入约束，或采用带正分母的联合参数化；本审计没有测试这些方法。确定性的 r2 证据包包含 174 条唯一的“工况–策略–种子”记录，并保留 r1 导出缺陷作为被替代的审计轨迹。详见[协议](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/protocol.json)、[结果摘要](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/summary.json)、[核验记录](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/verification.json)、[逐工况 CSV](../evidence/local_studies/wp2_cop_ratio_postprocessing_20261202_r2/per_case_predictions.csv)和[审计脚本](../examples/audit_wp2_cop_ratio_postprocessing.py)。

## Training-time COP identity screen / 训练期 COP 恒等约束筛选

A fixed-budget follow-up tested a training-time consistency penalty while keeping the same four parameter-stratified folds and the same 29 valid training-role OOF cases. The candidate MLP uses the seven scalar inputs and predicts six standardized outputs: $Q_{cool}$, $W_{pump}$, COP, SCP, maximum temperature span and $W_{total,COP}$. Its architecture is **7 → 32 → 32 → 6** with SiLU activations and AdamW. The loss is the standardized six-target MSE plus

$$
\lambda\left(\widehat{\mathrm{COP}}-\frac{\widehat{Q}_{cool}}{\operatorname{softplus}(\widehat{W}_{total,COP})}\right)^2,
$$

where the positive denominator is used during training. The screen covered two training policies, two penalty strengths ($\lambda=0.1$ and $0.5$), four folds and three seeds: **48 new fits**, **24 baseline checkpoint replays**, and **0 physical-solver calls**. Calibration and historical test rows remained closed.

| Training policy / 训练策略 | $\lambda$ | COP RMSE change | Identity-residual change | Gate |
|---|---:|---:|---:|---|
| All training rows / 全部训练记录 | 0.1 | +2.50% | −28.7% | Reject / 拒绝 |
| Physics-valid rows only / 仅物理有效记录 | 0.1 | +3.88% | −64.3% | Reject / 拒绝 |
| All training rows / 全部训练记录 | 0.5 | +20.56% | −38.8% | Reject / 拒绝 |
| Physics-valid rows only / 仅物理有效记录 | 0.5 | +7.14% | −70.3% | Reject / 拒绝 |

The identity residual fell in every branch, and predicted total work remained positive. However, no branch achieved a mean COP-RMSE improvement together with the required seed-wise improvement rule. Parameter 2 contains only four scored OOF cases and is descriptive. The direct five-output COP model therefore remains the scalar reference; the identity penalty is retained as a negative training-method result rather than a promoted model. The evidence bundle is [protocol](../evidence/local_studies/wp2_cop_identity_loss_20261202_r1/protocol.json), [summary](../evidence/local_studies/wp2_cop_identity_loss_20261202_r1/summary.json), [verification](../evidence/local_studies/wp2_cop_identity_loss_20261202_r1/verification.json) and [screen script](../examples/wp2_cop_identity_loss_screen.py).

固定预算的后续筛选在相同的四折参数分层划分和 29 个有效训练角色 OOF 工况上测试训练期恒等约束。候选 MLP 使用 7 个标量输入，预测六个标准化输出：$Q_{cool}$、$W_{pump}$、COP、SCP、最大温差和 $W_{total,COP}$。结构为 **7 → 32 → 32 → 6**，激活函数为 SiLU，优化器为 AdamW。损失为六目标标准化 MSE 加上

$$
\lambda\left(\widehat{\mathrm{COP}}-\frac{\widehat{Q}_{cool}}{\operatorname{softplus}(\widehat{W}_{total,COP})}\right)^2,
$$

训练时使用正分母。筛选覆盖两种训练策略、两个约束强度（$\lambda=0.1$ 和 $0.5$）、四折和三种子，共 **48 次新拟合**、**24 个基线检查点回放**和 **0 次物理求解器调用**；校准集和历史测试集均保持关闭。

恒等残差在所有分支均降低，预测总功始终为正，但没有分支同时满足平均 COP RMSE 改善和预先规定的逐种子改善条件。Parameter 2 只有 4 个评分 OOF 工况，结果仅作描述。因此当前标量参考仍为直接输出的五目标模型；恒等约束作为负面的训练方法结果保留，不晋升为默认模型。证据见[实验协议](../evidence/local_studies/wp2_cop_identity_loss_20261202_r1/protocol.json)、[结果摘要](../evidence/local_studies/wp2_cop_identity_loss_20261202_r1/summary.json)、[核验记录](../evidence/local_studies/wp2_cop_identity_loss_20261202_r1/verification.json)和[筛选脚本](../examples/wp2_cop_identity_loss_screen.py)。

## Leakage-safe failure-risk diagnostic / 无泄漏失败风险诊断

A separate diagnostic fit a class-balanced Logistic model to the five physical design features and two material indicators. Standardization and fitting were repeated inside each of five training folds. The 37-case training OOF result reached ROC-AUC **0.832**, average precision **0.491** and Brier score **0.149**. The frozen model was then evaluated on the untouched roles. The calibration role contains **13 valid and 0 invalid cases**, so calibration metrics are unavailable. The 13-case test role contains one invalid case and gives ROC-AUC **0.417**, average precision **0.125** and balanced accuracy **0.417**. The invalid test case `paper220_reca_101_r40_t200_p0870_v0909_t2p4_1c` was missed at the fixed 0.5 threshold.

另行使用 5 个物理设计特征和 2 个材料指标拟合类别平衡 Logistic 模型。标准化和拟合均在 5 折训练划分内部独立执行。37 个训练工况的 OOF 结果 ROC-AUC 为 **0.832**，平均精确率为 **0.491**，Brier 分数为 **0.149**。随后对未参与拟合的角色进行冻结评估。校准角色包含 **13 个有效工况和 0 个无效工况**，因此无法计算校准指标。13 个测试工况包含 1 个无效工况，ROC-AUC 为 **0.417**，平均精确率为 **0.125**，平衡准确率为 **0.417**。唯一的测试无效工况 `paper220_reca_101_r40_t200_p0870_v0909_t2p4_1c` 在固定 0.5 阈值下被漏判。

This result is a leakage-safe ranking diagnostic for the reconciled historical labels. The label source combines case-index status and attrition dispositions, and the calibration role lacks the negative class. It does not authorize new-design acceptance or establish independent failure-label reliability. The machine-readable audit is [audit.json](../evidence/local_studies/wp2_failure_risk_oof_20261126/audit.json).

该结果是针对已对账历史标签的无泄漏排序诊断。标签来源同时包含 case index 状态和 attrition disposition，校准角色缺少无效类。该结果不授权新设计接受，也不能建立独立失败标签可靠性。机器可读审计见 [audit.json](../evidence/local_studies/wp2_failure_risk_oof_20261126/audit.json)。

## Masked-regression and source-status multitask screen / 掩码回归与来源状态多任务筛选

A follow-up used all 37 original training-role cases in four-fold OOF, scoring regression only on the 29 valid cases and source status on all 37 cases. The shared MLP used a six-target masked regression head and a separate binary source-status head. Non-valid rows received no regression loss; their heterogeneous reconciled labels were used only by the status task. Two loss weights, 0.1 and 0.5, were compared with all-row, valid-only and masked-regression controls. Three seeds per fold produced 60 fits and 180 networks in 85.3 CPU seconds. Calibration/test rows and physical-solver calls: zero.

The shared multitask candidates did not dominate the masked-regression control across the five formal targets and both parameter groups. Their source-status OOF average precision was **0.358/0.317** at λ=0.1/0.5, below the independent balanced-Logistic baseline (**0.404**); the corresponding Brier scores were **0.214/0.275**, versus **0.168** for Logistic. The status target combines physics-gate, execution-domain and non-exportable records and is not an independent physical-failure endpoint. No branch is promoted. The evidence is in the [bilingual report](WP2_FAILURE_AWARE_MULTITASK_20261202.md), [protocol](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/protocol.json), [summary](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/summary.json), [verification](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/verification.json) and [training entry point](../examples/wp2_failure_aware_multitask_screen.py).

后续实验使用原训练角色全部 37 个工况进行四折 OOF：回归只在 29 个有效工况上评分，来源状态在全部 37 个工况上评分。共享 MLP 设置六目标掩码回归头和独立二元来源状态头。非有效记录不参与回归损失；其异质对账标签仅用于状态任务。实验比较了 λ=0.1 和 0.5 两种损失权重，并与全记录、仅有效记录及掩码回归控制组对照。每折三个种子，共 60 次拟合、180 个网络，CPU 用时 85.3 秒。calibration/test 记录与物理求解器调用均为零。

共享多任务候选在五个正式目标和两个参数组上均未一致超过掩码回归控制组。来源状态 OOF 平均精确率在 λ=0.1/0.5 时为 **0.358/0.317**，低于独立类别平衡 Logistic 基线（**0.404**）；对应 Brier 分数为 **0.214/0.275**，高于 Logistic 的 **0.168**。来源状态混合物理门失败、执行域失败和不可导出记录，不是独立物理失效终点。没有分支晋升。详见[双语报告](WP2_FAILURE_AWARE_MULTITASK_20261202.md)、[协议](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/protocol.json)、[摘要](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/summary.json)、[核验](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/verification.json)和[训练入口](../examples/wp2_failure_aware_multitask_screen.py)。
