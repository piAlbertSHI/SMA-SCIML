# WP6 cross-material calibration audit / WP6 跨材料校准审计

The existing five-member ensemble predictions were reused to test how a 90% simultaneous conformal interval changes when calibration and evaluation materials differ. No model was retrained and no solver was called.

本审计复用已有五成员集成预测，检查 90% simultaneous conformal 区间在校准材料和评价材料不同时的变化。没有重训模型，也没有调用求解器。

## Audit scope / 审计范围

- The main calibration split contains 12 Parameter 1 and 1 Parameter 2 cases in the saved scalar snapshot.
- The Parameter 1-only calibration subset has 12 cases and yields a finite 90% interval under the existing finite-sample rule.
- The Parameter 2-only calibration subset contains one case, so its 90% order statistic is unbounded.
- The Parameter 1-calibrated interval evaluated on all seven Parameter 2 cases is a descriptive material-transfer diagnostic.

- 保存的标量快照中，主校准划分包含 12 个 Parameter 1 和 1 个 Parameter 2 工况。
- 只使用 Parameter 1 校准子集时有 12 个工况，在现有有限样本规则下可以得到有限的 90% 区间。
- 只使用 Parameter 2 校准子集时只有 1 个工况，因此 90% 次序统计量要求无界区间。
- 用 Parameter 1 校准并在 7 个 Parameter 2 工况上评价属于描述性材料迁移诊断。

Machine-readable evidence is stored in [audit.json](../evidence/local_studies/wp6_cross_material_calibration_20261124/audit.json).

机器可读证据见 [audit.json](../evidence/local_studies/wp6_cross_material_calibration_20261124/audit.json)。

## Boundary / 边界

The cross-material result does not establish independent calibration, accepted-prediction risk or new-design safety. The WP6 risk gate remains closed until an independent calibration cohort, an engineering uncertainty limit and frozen solver confirmation are available.

跨材料结果不能建立独立校准、接受预测风险或新设计安全性。WP6 风险门保持关闭，直到具备独立校准队列、工程不确定性限值和冻结求解器回验。
