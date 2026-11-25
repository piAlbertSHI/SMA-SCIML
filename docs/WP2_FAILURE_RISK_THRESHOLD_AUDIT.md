# WP2 failure-risk threshold audit / WP2 失败风险阈值审计

This diagnostic applies a fixed high-recall threshold rule to the existing 63-case failure-risk features. It repeats the leakage-safe five-fold OOF logistic procedure, selects the smallest threshold with full invalid-case sensitivity on train OOF only, and then reports the frozen threshold on calibration and test roles. No labels are changed and no new-design acceptance is authorized.

该诊断对现有 63 例失败风险特征应用固定的高召回阈值规则。它重算无泄漏五折 OOF Logistic 流程，只使用训练 OOF 选择达到全部无效工况召回的最小阈值，再将冻结阈值报告到 calibration 和 test 分区。标签不作修改，也不授权新设计接受。

## Result / 结果

The selected threshold is **0.05**. It reaches 100% invalid-case sensitivity on train OOF and flags **62.1%** of valid train cases for rejection. On the 13-case test role it identifies the single invalid case, while rejecting **58.3%** of valid cases. The calibration role contains no invalid cases, so calibration coverage and false-negative reliability remain unavailable.

选定阈值为 **0.05**。训练 OOF 上无效工况召回率为 100%，同时将 **62.1%** 的有效训练工况标记为拒绝。13 例 test 分区中识别出唯一的无效工况，同时拒绝 **58.3%** 的有效工况。calibration 分区没有无效工况，因此仍无法估计 calibration 覆盖率和漏判可靠性。

The threshold is retained as a descriptive risk-screening diagnostic. It does not close the WP2 reliability boundary because the calibration class is one-sided, the test invalid count is one, and the labels are reconciled source-status labels rather than an independent failure experiment.

该阈值作为描述性风险筛选诊断保留。WP2 可靠性边界仍开放，因为 calibration 类别单一、test 无效工况只有 1 例，且当前标签来自源状态对账，不是独立失败实验。

## Evidence / 证据

- [Machine-readable audit](../evidence/local_studies/wp2_failure_risk_thresholds_20261126/audit.json)
- [Base OOF diagnostic](../evidence/local_studies/wp2_failure_risk_oof_20261126/audit.json)
- [Threshold audit implementation](../examples/audit_wp2_failure_risk_thresholds.py)
