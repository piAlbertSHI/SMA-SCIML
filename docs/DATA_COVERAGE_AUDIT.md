# Historical data coverage audit / 历史数据覆盖审计

The archived single-cycle corpus and the multicycle HRO snapshot serve different roles. This audit records their coverage without treating material-conditioned comparisons as unseen-domain validation.

单循环归档语料与多循环 HRO 快照承担不同职责。本审计记录覆盖范围，不把材料条件对照当作未见域验证。

## Current coverage / 当前覆盖

- The archived single-cycle corpus contains 63 valid cases with 56 Parameter 1 and 7 Parameter 2 cases, five radius values, five thickness values and exchange durations of 2.0, 2.4 and 2.8 seconds. The Parameter 2 cases occupy only three of the five material–geometry combinations.
- The multicycle HRO snapshot contains 12 cases with two- and three-cycle horizons. Four cases form the held-out cohort, including two three-cycle cases.
- The saved HRO state and field snapshots contain no independent-grid cohort, no longer-than-three-cycle cohort and no experimental or FE cross-validation data.

- 单循环归档包含 63 个有效工况，其中 Parameter 1 为 56 个、Parameter 2 为 7 个，覆盖 5 个半径值、5 个厚度值，以及 2.0、2.4 和 2.8 秒换热时长。Parameter 2 只出现在 5 个材料—几何组合中的 3 个。
- 多循环 HRO 快照包含 12 个工况，覆盖两循环和三循环预测。留出组为 4 个工况，其中 2 个为三循环工况。
- 已保存的 HRO 状态和场快照没有独立网格工况、超过三循环的工况，也没有实验或 FE 交叉验证数据。

The machine-readable record is [coverage.json](../evidence/local_studies/dataset_coverage_20261124/coverage.json). The executable audit reads the existing dataset indexes and HRO snapshot only.

机器可读记录见 [coverage.json](../evidence/local_studies/dataset_coverage_20261124/coverage.json)。可执行审计只读取现有数据集索引和 HRO 快照。

A current-source material boundary audit is recorded in [material_generalization_boundary_20261203_r1/summary.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/summary.json), with replay checks in [verification.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/verification.json). It binds the current 63-case index and scalar split to the hash-linked 12-case historical expansion. Both cohorts contain exactly **Parameter 1** and **Parameter 2**; the current archive has 56/7 cases and the historical expansion has 6/6 cases, with one three-cycle case per group. No categorical Parameter 3 is present, and continuous geometry or operating variation is not treated as a new material group.

当前源级材料边界审计见 [material_generalization_boundary_20261203_r1/summary.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/summary.json)，回放核验见 [verification.json](../evidence/local_studies/material_generalization_boundary_20261203_r1/verification.json)。该审计将当前 63 工况索引和标量划分与带哈希的 12 工况历史扩展绑定。两套数据都只有 **Parameter 1** 和 **Parameter 2**；当前归档工况数为 56/7，历史扩展为 6/6，每个组各有一个三循环工况。当前没有类别意义上的 Parameter 3，连续几何和运行变化也不作为新的材料组。

## Claim boundary / 结论边界

The archive supports material-conditioned diagnostics and structured coverage analysis. It does not establish material holdout, independent-grid transfer, thickness-ratio transfer, longer-horizon stability or experimental validity. New design acceptance remains subject to the WP6 risk gate and a frozen solver confirmation.

归档支持材料条件诊断和结构化覆盖分析，但尚未建立未见材料、独立网格、厚径比迁移、长时域稳定性或实验有效性。新设计接受仍需通过 WP6 风险门和冻结求解器回验。

```bash
python -m examples.audit_dataset_coverage \
  --dataset-root <path-to-gx101r1/SciML/datasets/v12-learning-existing63-20260910> \
  --output evidence/local_studies/dataset_coverage_20261124
```
