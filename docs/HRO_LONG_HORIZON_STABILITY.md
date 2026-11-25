# HRO long-horizon stability / HRO 长时滚动稳定性

The model-only audit [audit.json](../evidence/local_studies/wp3_hro_long_horizon_stability_20261124/audit.json) rolls an existing HRO checkpoint through six cycles for all eight historical training cases. It checks finite explicit states, finite learned memories, phase bounds and exact continuation after persisting the cycle-3 state plus the 256-dimensional hidden vector.

模型运行时审计 [audit.json](../evidence/local_studies/wp3_hro_long_horizon_stability_20261124/audit.json) 使用已有 HRO 检查点，对 8 个历史训练工况滚动运行 6 个循环。审计检查显式状态有限性、学习型隐状态有限性、相分数范围，以及保存第 3 循环状态和 256 维隐状态后继续运行的精确一致性。

This is execution-stability evidence. The archive has no six-cycle physical truth, so the result does not establish long-horizon accuracy, material transfer or generalization beyond the recorded cycles.

该结果属于运行稳定性证据。归档没有 6 循环物理真值，因此不能据此宣称长时预测精度、材料迁移或超出历史循环范围的泛化能力。

The saved three-member fluid-separated HRO ensemble was also rolled through six model-only cycles on the eight historical training cases. All members remained finite and phase-bounded. The cycle-wise seed spread of the SMA and HTF4 state RMS stayed below **0.045 K** and **0.015 K**, respectively, while the mean hidden-state norm increased from **4.77** to **5.91**. This is a multi-seed execution-stability diagnostic. It does not add physical truth or authorize long-horizon accuracy claims.

保存的三成员流体分离 HRO 集成也在 8 个历史训练工况上进行了 6 循环模型滚动。所有成员始终有限，相分数保持在合法范围内。SMA 和 HTF4 状态 RMS 的种子间离散度分别低于 **0.045 K** 和 **0.015 K**，平均隐状态范数从 **4.77** 增至 **5.91**。该结果属于多种子运行稳定性诊断，没有增加物理真值，也不授权长时预测精度结论。

The machine-readable ensemble audit is [summary.json](../evidence/local_studies/hro_ensemble_long_horizon_20261126_r2/summary.json).

机器可读集成审计见 [summary.json](../evidence/local_studies/hro_ensemble_long_horizon_20261126_r2/summary.json)。
