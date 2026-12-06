# Confirmed time-gated HTF residual / 已确认的时间门控 HTF 残差

This report records the matched three-seed confirmation and the subsequent
held-out three-cycle replay of the time-gated HTF residual. The public labels
are **Parameter 1** and **Parameter 2**. Historical dataset keys remain in the
machine-readable evidence for exact replay.

本报告记录时间门控 HTF 残差的同预算三种子确认，以及随后在留出三循环工况上的回放。对外参数标签统一使用 **Parameter 1** 和 **Parameter 2**。历史数据键保留在机器可读证据中，以支持精确回放。

## Protocol / 协议

The confirmation reused the fixed six-case fitting split and two-case internal
validation split. It trained the selected `fluid_time_residual_025` branch for
200 updates with seeds 20261121, 20261122 and 20261123. The matched Reference
HRO uses the protected-state confirmation under the same split, seeds and
budget. No physical solver was called during training or replay.

确认复用固定的 6 个拟合工况和 2 个内部验证工况。选定的
`fluid_time_residual_025` 分支使用 20261121、20261122、20261123 三个种子，
每种子训练 200 次。匹配 Reference HRO 使用相同划分、种子和预算的状态保护确认。
训练和回放均未调用物理求解器。

| Internal validation metric / 内部验证指标 | Reference HRO | Time-gated HTF residual | Change / 变化 |
|---|---:|---:|---:|
| SMA entry RMSE / SMA 入口 RMSE | 0.6221 K | 0.6217 K | −0.07% |
| HTF entry RMSE / HTF 入口 RMSE | 0.2078 K | 0.2069 K | −0.45% |
| SMA future-field RMSE / SMA 后续场 RMSE | 0.6686 K | 0.6660 K | −0.39% |
| HTF future-field RMSE / HTF 后续场 RMSE | 0.7186 K | 0.7115 K | −0.98% |
| Combined future-field RMSE / 合并后续场 RMSE | 0.6936 K | **0.6887 K** | **−0.70%** |
| Parameter 1 combined field / Parameter 1 合并场 | 0.5142 K | 0.5126 K | −0.31% |
| Parameter 2 combined field / Parameter 2 合并场 | 0.8329 K | 0.8260 K | −0.82% |

The state and entry gates remained within the registered tolerances for all
three seeds. The internal result is a small, consistent field improvement, not
a basis for changing the public benchmark default by itself.

三种子均保持状态和入口门槛。内部结果显示场误差有小幅且一致的改善，单凭这一结果不足以改变公共基准默认方案。

## Held-out three-cycle replay / 留出三循环回放

The post-selection audit replayed both checkpoints on the four archived test
cases, including the two three-cycle cases. It opened no new training path and
made zero solver calls.

选择后审计在 4 个归档测试工况上回放两个检查点，其中包含 2 个三循环工况。审计没有新增训练，也没有调用物理求解器。

| Cycle 3 · Cooling stage field RMSE / 第三循环·冷却阶段场 RMSE | Reference HRO | Time-gated HTF residual | Change / 变化 |
|---|---:|---:|---:|
| SMA field / SMA 场 | 1.5233 K | 1.5366 K | +0.87% |
| HTF field / HTF 场 | 0.8170 K | **0.8108 K** | **−0.76%** |

The HTF improvement is present for all three seeds. The SMA field changes are
mixed by seed and the mean worsens by 0.87%. The residual therefore remains a
research branch and is not merged into the public default recipe. Its evidence
supports a targeted HTF propagation study while preserving the current
state-priority default.

HTF 改善在三个种子上均成立。SMA 场逐种子变化方向不一致，三种子均值退步 0.87%。因此该残差保留为研究分支，不合并到公共默认方案。现有证据支持继续研究 HTF 后段传播，同时保留当前状态优先默认方案。

## Evidence and verification / 证据与核验

- [Three-seed confirmation summary](../evidence/experiments/hro_time_residual_confirmation_20261130_r1/summary.json)
- [Three-seed confirmation protocol](../evidence/experiments/hro_time_residual_confirmation_20261130_r1/protocol.json)
- [Confirmation runner and verifier](../examples/confirm_hro_time_residual.py)
- [Held-out post-selection summary](../evidence/local_studies/hro_time_residual_confirmation_postselection_20261130_r1/summary.json)
- [Post-selection runner](../examples/audit_hro_time_residual_confirmation_postselection.py)

The confirmation replay verified three checkpoints. The held-out audit verified
six checkpoint replays across two candidates and three seeds. Both records
state zero fresh training calls and zero physical-solver calls.

确认回放核验了 3 个检查点。选择后审计核验了 2 个候选、3 个种子共 6 次检查点回放。两份记录均显示新增训练调用为 0、物理求解器调用为 0。
