# WP6 readiness audit / WP6 就绪审计

The current WP6 archive contains a five-member ensemble and offline acquisition comparisons. It provides a useful historical uncertainty and selection diagnostic, but it does not provide independent calibration or safe acceptance of new designs.

当前 WP6 归档包含五成员集成和离线选样对照。它可以用于历史数据的不确定性和选样诊断，但不能提供独立校准或新设计安全接受结论。

The six-target ensemble has test RMSE records and error–uncertainty Spearman correlations between **0.198** and **0.489**. The acquisition archive compares random, uncertainty and composite strategies at budgets 12, 17 and 22. The composite final budget reduces the stored seed-mean vector, but that comparison remains historical and offline.

六目标集成已有测试 RMSE，误差—不确定性 Spearman 相关系数范围为 **0.198–0.489**。选样归档比较了预算 12、17、22 下的随机、不确定性和复合策略。复合策略在最终预算下改善了归档种子均值向量，但该比较仍然是历史离线结果。

The open boundaries are independent calibration, accepted-prediction risk, unseen-material/geometric uncertainty, new-design solver confirmation and an engineering rejection rule.

开放边界包括独立校准、接受预测后的风险、未见材料/几何不确定性、新设计求解器回验和工程拒绝规则。

Machine-readable evidence is stored in [audit.json](../evidence/local_studies/wp6_readiness_20261124/audit.json).

The current gate result is recorded in [wp6_risk_gate_20261124/audit.json](../evidence/local_studies/wp6_risk_gate_20261124/audit.json).

The saved ensemble was further audited under a Parameter 1-to-Parameter 2 conformal transfer in [WP6 cross-material calibration](WP6_CROSS_MATERIAL_CALIBRATION.md). The result remains descriptive because the Parameter 2 calibration cohort contains one case and no independent accepted-prediction cohort exists.

## Explicit risk gate / 显式风险门

The repository now provides [`SciML/evaluation/wp6_risk_gate.py`](../SciML/evaluation/wp6_risk_gate.py). It returns `accept` only when the declared uncertainty limit is satisfied and all five evidence flags are true. The required evidence covers independent calibration, unseen-domain validation, new-design solver confirmation, a complete energy contract and declared engineering limits. Missing evidence produces `reject` with named reasons. The utility does not assign an engineering limit or convert ensemble spread into a safety probability.

仓库新增 [`SciML/evaluation/wp6_risk_gate.py`](../SciML/evaluation/wp6_risk_gate.py)。只有在声明的不确定性限值满足且 5 个证据标志全部为真时，它才返回 `accept`。所需证据包括独立校准、未见域验证、新设计求解器回验、完整能量契约和已声明工程限值。证据缺失时返回带具体原因的 `reject`。该工具不会替用户指定工程限值，也不会把集成离散度转换为安全概率。

The current WP6 archive fails this gate by design because independent calibration, accepted-prediction risk, unseen-domain confirmation and new-design solver validation remain open. The historical ensemble and acquisition results remain diagnostic evidence.

当前 WP6 归档按设计会被该门拒绝，因为独立校准、接受预测风险、未见域确认和新设计求解器验证仍未完成。历史集成和选样结果继续作为诊断证据。
