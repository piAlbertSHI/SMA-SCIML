# HRO long-horizon stability / HRO 长时滚动稳定性

The model-only audit [audit.json](../evidence/local_studies/wp3_hro_long_horizon_stability_20261124/audit.json) rolls an existing HRO checkpoint through six cycles for all eight historical training cases. It checks finite explicit states, finite learned memories, phase bounds and exact continuation after persisting the cycle-3 state plus the 256-dimensional hidden vector.

模型运行时审计 [audit.json](../evidence/local_studies/wp3_hro_long_horizon_stability_20261124/audit.json) 使用已有 HRO 检查点，对 8 个历史训练工况滚动运行 6 个循环。审计检查显式状态有限性、学习型隐状态有限性、相分数范围，以及保存第 3 循环状态和 256 维隐状态后继续运行的精确一致性。

This is execution-stability evidence. The archive has no six-cycle physical truth, so the result does not establish long-horizon accuracy, material transfer or generalization beyond the recorded cycles.

该结果属于运行稳定性证据。归档没有 6 循环物理真值，因此不能据此宣称长时预测精度、材料迁移或超出历史循环范围的泛化能力。
