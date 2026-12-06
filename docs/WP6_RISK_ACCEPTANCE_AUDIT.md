# WP6 risk acceptance audit / WP6 风险接受审计

The acceptance audit [audit.json](../evidence/local_studies/wp6_acceptance_gate_20261124/audit.json) applies the conservative WP6 gate to the existing ensemble predictions. It sets the uncertainty limit from the 95th percentile of the maximum normalized ensemble spread on the calibration partition, then evaluates the held-out test cases.

接受审计 [audit.json](../evidence/local_studies/wp6_acceptance_gate_20261124/audit.json) 将保守 WP6 门应用于现有集成预测。审计使用校准分区中最大归一化集成离散度的 95% 分位数确定不确定性上限，再评价留出的测试工况。

Every test prediction is rejected because the evidence manifest deliberately leaves independent calibration, unseen-domain validation, new-design solver confirmation, the energy contract and engineering limits false. The rejection is an explicit safety decision and does not imply that the ensemble has no predictive value inside its historical domain.

所有测试预测均被拒绝，因为证据清单明确将独立校准、未见域验证、新设计求解器回验、能量契约和工程限制设置为未满足。该拒绝是显式安全决策，不表示集成模型在历史域内没有预测价值。

## HRO ensemble spread diagnostic / HRO 集成离散度诊断

The selected three-member HRO ensemble was replayed on the two internal validation cases and four historical test cases. Test-case spread co-varies with realized error at **0.954** for state RMSE and **0.944** for future-field RMSE. The mean two-sigma coverage is only **22.2%** for states and **53.5%** for future fields on the test cohort. The ensemble spread is therefore useful as a relative risk signal, but it is not a calibrated uncertainty interval. The WP6 acceptance verdict remains reject because the independent calibration, unseen-domain validation, new-design solver confirmation, energy contract and engineering limits are still absent.

选定的三成员 HRO 集成在 2 个内部验证工况和 4 个历史测试工况上完成重放。测试工况中，离散度与实际误差的相关系数在状态 RMSE 上为 **0.954**，在未来场 RMSE 上为 **0.944**。测试集平均二倍标准差覆盖率只有状态 **22.2%**、未来场 **53.5%**。因此集成离散度可以作为相对风险信号，但还不是经过校准的不确定性区间。由于独立校准、未见域验证、新设计求解器回验、能量契约和工程限制仍未建立，WP6 接受结论继续为拒绝。

Evidence is recorded in [hro ensemble uncertainty summary](../evidence/local_studies/hro_ensemble_uncertainty_20261125/summary.json). The diagnostic makes no engineering acceptance claim and uses zero new training calls and zero new solver calls.

证据记录在 [HRO 集成不确定性摘要](../evidence/local_studies/hro_ensemble_uncertainty_20261125/summary.json)。该诊断不作工程接受声明，没有新增训练调用，也没有新增求解器调用。

## Valid-only conformal diagnostic / 有效子集 conformal 诊断

Using the reconciled labels, the existing scalar ensemble was recalibrated on the 13-case historical calibration split and evaluated on the 12 valid test cases. The calibration split contains no invalid rows, so the valid-only rule changes the train-scale floor and widens the mean interval widths by approximately **5%** for Qcool, pump work and COP-related targets. Historical simultaneous coverage is **100%** on 12 test cases, but the calibration rank is the maximum available order statistic. This remains a finite-sample historical diagnostic rather than independent engineering calibration.

使用已对账标签，对现有标量集成在 13 个工况的历史 calibration 划分上重新校准，并在 12 个有效测试工况上评价。calibration 划分没有无效行，因此有效子集规则主要改变训练尺度下限，使 Qcool、泵功和 COP 相关目标的平均区间宽度约增加 **5%**。历史测试集同时覆盖率为 **100%**，但校准秩已经达到当前样本可用的最高顺序统计量。该结果仍是有限样本历史诊断，不构成独立工程校准。

Evidence is recorded in [audit.json](../evidence/local_studies/wp6_valid_only_conformal_20261126/audit.json). The WP6 engineering acceptance gate remains closed.

证据记录在 [audit.json](../evidence/local_studies/wp6_valid_only_conformal_20261126/audit.json)。WP6 工程接受门继续关闭。

## HRO conformal follow-up / HRO conformal 后续诊断

A model-only conformal follow-up calibrated ensemble residual-to-spread ratios on the two internal validation cases and evaluated the resulting intervals on the four sealed historical test cases. The state multiplier was **19.93** and the future-field multiplier was **7.36**. Mean test coverage reached **86.2%** for states and **88.4%** for future fields against a 90% nominal level. The calibration sample is only two cases, and the empirical coverage remains below nominal, so the result is retained as a descriptive negative diagnostic. It does not authorize engineering acceptance or new-design rejection thresholds.

一次模型内 conformal 后续诊断使用 2 个内部验证工况校准集成残差与离散度的比值，并在 4 个封存历史测试工况上评价区间。状态乘子为 **19.93**，未来场乘子为 **7.36**。测试集平均覆盖率在 90% 名义水平下，状态为 **86.2%**，未来场为 **88.4%**。校准样本只有 2 个，实际覆盖率仍低于名义水平，因此该结果作为描述性负面诊断保留，不授权工程接受或新设计拒绝阈值。

Evidence is recorded in [audit.json](../evidence/local_studies/wp6_hro_conformal_20261126/audit.json). The engineering acceptance gate remains closed.

证据记录在 [audit.json](../evidence/local_studies/wp6_hro_conformal_20261126/audit.json)。工程接受门继续关闭。

The current WP6 acceptance boundary is consolidated in [wp6_acceptance_matrix_20261126_r1/audit.json](../evidence/local_studies/wp6_acceptance_matrix_20261126_r1/audit.json). It verifies the conservative rejection gate, ensemble coverage, valid-only calibration and HRO conformal follow-up in one replayable record. Every route remains descriptive and engineering acceptance remains disabled.

当前 WP6 接受边界汇总在 [wp6_acceptance_matrix_20261126_r1/audit.json](../evidence/local_studies/wp6_acceptance_matrix_20261126_r1/audit.json)。该记录统一回放保守拒绝门、集成覆盖率、有效子集校准和 HRO conformal 后续诊断。所有路径仍属于描述性证据，工程接受继续关闭。

A Cycle 3 · Cooling stage HTF time-radius profile is now recorded in [wp6_hro_uncertainty_profile_20261126_r1/summary.json](../evidence/local_studies/wp6_hro_uncertainty_profile_20261126_r1/summary.json). It locates where the two historical three-cycle cases fall outside two ensemble standard deviations and keeps the result descriptive.

Cycle 3 · Cooling stage HTF 时间—径向不确定性剖面记录在 [wp6_hro_uncertainty_profile_20261126_r1/summary.json](../evidence/local_studies/wp6_hro_uncertainty_profile_20261126_r1/summary.json)。它定位两个历史三循环工况在哪些时间和径向区间超出集成二倍标准差，并继续将结果限定为描述性证据。

![Cycle 3 · Cooling stage HTF ensemble coverage profile](../assets/research_v1/wp6_hro_uncertainty_profile.png)

The figure makes the common undercoverage pattern visible. The Parameter 2 entry window and the outer radial band are the most severe regions, followed by the Parameter 1 outer radial band. These regions are the current targets for state-to-field and ensemble calibration work.

该图直观显示了共同的覆盖不足模式。Parameter 2 入口时间段和外侧径向带最严重，随后是 Parameter 1 外侧径向带。这些区域是当前状态到场模型和集成校准的主要优化目标。
