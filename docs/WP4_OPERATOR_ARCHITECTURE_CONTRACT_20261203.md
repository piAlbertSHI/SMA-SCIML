# WP4 operator architecture contract audit / WP4 算子架构契约审计 — 2026-12-03

## English

The saved WP4 operator candidates share a valid field interface. The audit checked the four verified model families and the two fixed equal-weight candidates using the 74 aligned training-role OOF records (37 cases × stages 2 and 4).

| Contract | Result |
|---|---|
| Prediction tensor | `(74, 2, 50, 101)` for every family and candidate |
| Field channels | Two channels: SMA and HTF |
| Stage coverage | 37 records at heat-rejection stage and 37 at cooling stage |
| Parameter groups | 31 Parameter 1 cases and 6 Parameter 2 cases |
| Case grouping | 37 unique cases, exactly two stage records per case |
| Entry condition | Maximum absolute error at local time zero: 0 K for all six prediction sets |
| Finite values | All saved predictions and truth arrays finite |
| Calibration/test access | None |

The declared source interfaces are consistent: the branch/trunk operator families use 220 fold-standardized input features, FNO2D uses 18 declared condition features plus the standardized two-channel 101-node entry field, and all models produce the same two-channel 50 × 101 field with an exact entry gate. Public-facing group labels remain **Parameter 1** and **Parameter 2**.

This audit confirms interface compatibility for arithmetic averaging. It does not prove that the four architectures learn the same latent representation, and it does not authorize parameter-group routing, a learned gate, or a new constrained readout. The next technical decision must therefore be based on a separately frozen validation objective rather than on the reused OOF records.

Evidence: [audit script](../examples/audit_operator_architecture_contract.py), [protocol](../evidence/local_studies/operator_architecture_contract_20261203_r1/protocol.json), [summary](../evidence/local_studies/operator_architecture_contract_20261203_r1/summary.json), [verification](../evidence/local_studies/operator_architecture_contract_20261203_r1/verification.json), and [fixed ensemble report](WP4_OPERATOR_OOF_ENSEMBLE_20261203.md).

New training calls: **0**. New physical-solver calls: **0**. Calibration/test fields read: **0**.

## 中文

已保存的 WP4 算子候选共享一个有效的场预测接口。本次审计使用 74 条对齐的训练角色 OOF 场记录（37 个工况 × 放热阶段和冷却阶段），核对了四个已验证模型族和两个固定等权集成候选。

| 契约 | 结果 |
|---|---|
| 预测张量 | 所有模型和候选均为 `(74, 2, 50, 101)` |
| 场通道 | 两个通道：SMA、HTF |
| 阶段覆盖 | 放热阶段有 37 条，冷却阶段有 37 条 |
| 参数组 | 31 个 Parameter 1 工况、6 个 Parameter 2 工况 |
| 工况分组 | 37 个唯一工况，每个工况恰有两条阶段记录 |
| 入口条件 | 所有六个预测集合在局部时间零点的最大绝对误差均为 0 K |
| 有限性 | 所有保存预测和真值数组均为有限值 |
| 校准/测试访问 | 无 |

来源模型声明的接口一致：分支—主干算子使用 220 个按折标准化的输入特征，FNO2D 使用 18 个声明的条件特征和标准化的双通道 101 节点入口场，所有模型输出同样的双通道 50 × 101 场并保持精确入口门控。对外参数组名称继续使用 **Parameter 1** 和 **Parameter 2**。

本次审计确认了算术平均所需的接口兼容性，但不能证明四个架构学习到相同的潜在表示，也不能据此授权参数组路由、学习门控或新的约束读出。下一项技术决策应基于独立冻结的验证目标，而不能继续从复用的 OOF 记录中选择。

证据见：[审计脚本](../examples/audit_operator_architecture_contract.py)、[协议](../evidence/local_studies/operator_architecture_contract_20261203_r1/protocol.json)、[摘要](../evidence/local_studies/operator_architecture_contract_20261203_r1/summary.json)、[核验记录](../evidence/local_studies/operator_architecture_contract_20261203_r1/verification.json)和[固定集成报告](WP4_OPERATOR_OOF_ENSEMBLE_20261203.md)。

新增训练调用：**0**。新增物理求解器调用：**0**。读取校准/测试场：**0**。
