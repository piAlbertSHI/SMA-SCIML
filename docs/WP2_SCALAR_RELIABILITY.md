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

## Failure-label reconciliation / 失败标签重conciliation

The 63-case scalar snapshot now has a complete case-level status reconciliation. Fifty-seven rows match the current paper220 case index with exact radius, thickness, pressure, flush-ratio and exchange-duration features. The remaining six IDs match the predeclared attrition ledger. The resulting label set contains **54 physics-valid cases** and **9 invalid cases**. The invalid group contains three case-index physics-gate failures, three terminal execution-domain failures and three completed non-exportable negatives. Eight invalid rows are in the training split and one is in the test split.

63 例标量快照现已完成工况级状态对账。57 行与当前 paper220 case index 精确匹配，半径、厚度、压力、冲洗比例和换热时长全部一致。剩余 6 个工况 ID 与预先登记的 attrition ledger 一一匹配。最终标签包含 **54 个 physics-valid 工况**和 **9 个无效工况**。无效组由 3 个 case index 物理门失败、3 个终止执行域失败和 3 个已完成但不可导出的负例组成。8 个无效工况位于训练划分，1 个位于测试划分。

The historical target rows are preserved for traceability. They are excluded from physics-valid performance claims, and this audit does not rewrite the snapshot or retrain the scalar model. A leakage-safe training policy for valid-only surrogate claims remains open. The reconciliation evidence is [audit.json](../evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json).

历史目标行保留用于追溯。它们不得用于 physics-valid 性能结论，本审计没有改写快照，也没有重新训练标量模型。面向 valid-only 代理的无泄漏训练策略仍待完成。标签对账证据见 [audit.json](../evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json)。

## Valid-subset training comparison / 有效子集训练对比

A fixed-budget three-seed comparison tested the existing three-member MLP ensemble with all 37 training rows and with only the 29 reconciled physics-valid rows. Evaluation used the 12 valid cases in the historical test split. The valid-only policy reduced mean RMSE for COP by **23.0%**, SCP by **18.2%** and maximum temperature span by **6.2%**, while increasing Qcool by **14.8%**, pump work by **29.4%** and total COP work by **18.5%**. No policy is promoted because the target trade-off is mixed and the comparison is limited to the historical snapshot.

固定预算的 3 种子对比使用现有三成员 MLP 集成，分别训练全部 37 行训练数据和仅包含 29 个 physics-valid 工况的训练数据。评价只使用历史测试划分中的 12 个有效工况。有效子集方案使 COP RMSE 降低 **23.0%**、SCP 降低 **18.2%**、最大温差降低 **6.2%**，但 Qcool 增加 **14.8%**、泵功增加 **29.4%**、COP 总功增加 **18.5%**。由于目标之间存在取舍，且对比仅基于历史快照，当前不提升任何一种策略为默认方案。

The comparison is recorded in [summary.json](../evidence/local_studies/wp2_valid_subset_training_20261125/summary.json). It used six new learning-only fits and zero solver calls.

对比结果记录在 [summary.json](../evidence/local_studies/wp2_valid_subset_training_20261125/summary.json)。该实验使用 6 次新的纯学习拟合，没有调用求解器。

## Leakage-safe failure-risk diagnostic / 无泄漏失败风险诊断

A separate diagnostic fit a class-balanced Logistic model to the five physical design features and two material indicators. Standardization and fitting were repeated inside each of five training folds. The 37-case training OOF result reached ROC-AUC **0.832**, average precision **0.491** and Brier score **0.149**. The frozen model was then evaluated on the untouched roles. The calibration role contains **13 valid and 0 invalid cases**, so calibration metrics are unavailable. The 13-case test role contains one invalid case and gives ROC-AUC **0.417**, average precision **0.125** and balanced accuracy **0.417**. The invalid test case `paper220_reca_101_r40_t200_p0870_v0909_t2p4_1c` was missed at the fixed 0.5 threshold.

另行使用 5 个物理设计特征和 2 个材料指标拟合类别平衡 Logistic 模型。标准化和拟合均在 5 折训练划分内部独立执行。37 个训练工况的 OOF 结果 ROC-AUC 为 **0.832**，平均精确率为 **0.491**，Brier 分数为 **0.149**。随后对未参与拟合的角色进行冻结评估。校准角色包含 **13 个有效工况和 0 个无效工况**，因此无法计算校准指标。13 个测试工况包含 1 个无效工况，ROC-AUC 为 **0.417**，平均精确率为 **0.125**，平衡准确率为 **0.417**。唯一的测试无效工况 `paper220_reca_101_r40_t200_p0870_v0909_t2p4_1c` 在固定 0.5 阈值下被漏判。

This result is a leakage-safe ranking diagnostic for the reconciled historical labels. The label source combines case-index status and attrition dispositions, and the calibration role lacks the negative class. It does not authorize new-design acceptance or establish independent failure-label reliability. The machine-readable audit is [audit.json](../evidence/local_studies/wp2_failure_risk_oof_20261126/audit.json).

该结果是针对已对账历史标签的无泄漏排序诊断。标签来源同时包含 case index 状态和 attrition disposition，校准角色缺少无效类。该结果不授权新设计接受，也不能建立独立失败标签可靠性。机器可读审计见 [audit.json](../evidence/local_studies/wp2_failure_risk_oof_20261126/audit.json)。
