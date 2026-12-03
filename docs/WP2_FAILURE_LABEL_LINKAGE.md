# WP2 failure-label linkage audit / WP2 失败标签关联审计

The original v1.0 static archive contains 270 failure-event rows and 3,840 scalar rows. A read-only join by `physical_case_id` matches all 256 `physical_design` events to scalar cases with consistent material, geometry, protocol and dataset metadata. The remaining 14 events belong to the separate `solver_validation` scope and have no scalar-case counterpart.

原始 v1.0 静态归档包含 270 条失败事件和 3,840 条标量记录。通过 `physical_case_id` 只读关联后，256 条 `physical_design` 事件全部匹配到标量工况，材料、几何、协议和数据集元数据一致。其余 14 条属于独立的 `solver_validation` 范围，没有对应标量工况。

The event archive records failed design status, failure stage and failure class. Its retained reason is still coarse for most rows. The common class is `design_valid_false`, with the historical source statement retained as the reason.

事件归档记录了失败状态、失败阶段和失败类别，但多数行的失败原因仍然较粗。主要类别为 `design_valid_false`，原因保留为历史来源中的原始说明。

This closes the physical-design portion of the static v1.0 event-to-scalar join. The 14 solver-validation events remain a separate validation corpus. The curated 63-case full-cycle scalar snapshot still has no bound failure-label column, so its independent failure-label reliability remains open.

该结果闭合了 v1.0 静态物理设计事件到标量工况的关联。14 条求解器验证事件继续作为独立验证语料。整理后的 63 例完整循环标量快照仍没有绑定失败标签列，因此完整循环的独立失败标签可靠性仍然开放。

Machine-readable curated evidence is stored in [audit.json](../evidence/local_studies/wp2_failure_label_linkage_curated_20261124/audit.json). Earlier join attempts are retained locally under the excluded `wp2_failure_label_linkage_20261124` directory.

The repository now exposes [`SciML/evaluation/failure_label_contract.py`](../SciML/evaluation/failure_label_contract.py). Its binding audit keeps an absent label unbound, filters event scopes explicitly and rejects conflicting duplicate labels. A second read-only check found zero case-ID overlap between the 63-case `scalar63.npz` snapshot and the 270-row v1.0 event archive, so the archive cannot be used as a surrogate label source. The current result is recorded in [wp2_failure_label_contract_20261124_r4/audit.json](../evidence/local_studies/wp2_failure_label_contract_20261124_r4/audit.json).

仓库新增 [`SciML/evaluation/failure_label_contract.py`](../SciML/evaluation/failure_label_contract.py)。该契约审计将缺失标签保持为未绑定，显式区分事件范围，并拒绝冲突的重复标签。第二次只读检查发现 63 例 `scalar63.npz` 快照与 270 行 v1.0 事件归档的 case ID 交集为零，因此不能把该归档当作替代标签源。当前结果记录在 [wp2_failure_label_contract_20261124_r4/audit.json](../evidence/local_studies/wp2_failure_label_contract_20261124_r4/audit.json)。

The scalar risk cohort also has no exact case-ID or canonical design-signature overlap with the 12-case HRO state-field snapshot. The machine-readable boundary audit is [wp2_hro_binding_20261126_r1/audit.json](../evidence/local_studies/wp2_hro_binding_20261126_r1/audit.json). It keeps state–field failure binding and scalar-risk prediction for HRO unauthorized.

标量风险工况与 12 例 HRO 状态—场快照之间也没有 case ID 或规范化设计签名交集。机器可读边界审计见 [wp2_hro_binding_20261126_r1/audit.json](../evidence/local_studies/wp2_hro_binding_20261126_r1/audit.json)。在共享工况级绑定导出前，状态—场失败绑定和将标量风险模型用于 HRO 的结论继续未授权。

## Current source-level boundary audit / 当前源级边界审计（2026-12-03）

The current 63-case scalar snapshot has been reconciled against its archived case index and attrition ledger. It contains 54 physics-valid cases and 9 invalid cases: 3 physical-validity negatives, 3 execution-domain failures, and 3 completed but non-exportable negatives. Eight of the nine invalid records are in the training split and one is in the test split. These categories remain separate; they are not collapsed into a single failure target.

当前 63 例标量快照已经与归档工况索引和 attrition ledger 完成对账。其中 54 例为物理有效工况，9 例为无效工况：3 例物理有效性负例、3 例执行域失败、3 例已完成但不可导出的负例。9 个无效记录中 8 个位于训练划分，1 个位于测试划分。这些类别继续分开保留，不合并成单一失败目标。

The boundary audit confirms that the scalar snapshot has no bound failure-label column and has zero case-ID overlap with the 270-row static failure-event archive. The 12-case HRO state-field snapshot also has zero exact case-ID overlap and zero canonical design-signature overlap with the scalar snapshot. It contains 10 two-cycle and 2 three-cycle cases. Therefore the archived static risk labels cannot be transferred to the current scalar snapshot or used as an HRO failure predictor.

边界审计确认，当前标量快照没有绑定失败标签列，与 270 条静态失败事件归档的 case ID 交集为 0。12 例 HRO 状态—场快照与当前标量快照的精确 case ID 交集和规范化设计签名交集也均为 0；其中包含 10 个两循环工况和 2 个三循环工况。因此，静态风险标签不能迁移到当前标量快照，也不能用于 HRO 失败预测。

The machine-readable result is [wp2_failure_linkage_boundary_20261203_r1](../evidence/local_studies/wp2_failure_linkage_boundary_20261203_r1/verification.json). This closes the current source-level boundary audit only. Independent full-cycle failure-label reliability and state–field failure binding remain open until a shared case-level export is produced.

机器可读结果见 [wp2_failure_linkage_boundary_20261203_r1](../evidence/local_studies/wp2_failure_linkage_boundary_20261203_r1/verification.json)。本结果只闭合当前源级边界审计；完整循环独立失败标签可靠性和状态—场失败绑定仍然开放，直到生成共享的工况级导出。
