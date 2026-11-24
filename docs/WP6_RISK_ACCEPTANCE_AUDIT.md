# WP6 risk acceptance audit / WP6 风险接受审计

The acceptance audit [audit.json](../evidence/local_studies/wp6_acceptance_gate_20261124/audit.json) applies the conservative WP6 gate to the existing ensemble predictions. It sets the uncertainty limit from the 95th percentile of the maximum normalized ensemble spread on the calibration partition, then evaluates the held-out test cases.

接受审计 [audit.json](../evidence/local_studies/wp6_acceptance_gate_20261124/audit.json) 将保守 WP6 门应用于现有集成预测。审计使用校准分区中最大归一化集成离散度的 95% 分位数确定不确定性上限，再评价留出的测试工况。

Every test prediction is rejected because the evidence manifest deliberately leaves independent calibration, unseen-domain validation, new-design solver confirmation, the energy contract and engineering limits false. The rejection is an explicit safety decision and does not imply that the ensemble has no predictive value inside its historical domain.

所有测试预测均被拒绝，因为证据清单明确将独立校准、未见域验证、新设计求解器回验、能量契约和工程限制设置为未满足。该拒绝是显式安全决策，不表示集成模型在历史域内没有预测价值。
