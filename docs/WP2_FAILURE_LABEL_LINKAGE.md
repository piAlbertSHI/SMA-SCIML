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
