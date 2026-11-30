# Boundary-balanced HTF continuation screen / 边界平衡 HTF 续训筛选

该筛选在中段 HTF 全径向目标之外加入低权重早段外侧 HTF 目标，检验是否能够保住早段边界，同时减少中段误差。控制分支和候选分支继续使用相同的来源检查点、优化器状态、随机状态、采样序列、三种子和内部验证划分。

This screen added a low-weight early-outer HTF objective to the all-radius mid-time HTF objective. It tested whether the early boundary could be retained while reducing mid-window error. The control and candidate branches used the same source checkpoints, optimizer states, random states, sampling sequences, three seeds and internal validation split.

## Protocol / 协议

| Item / 项目 | Setting / 设置 |
|---|---|
| Candidate / 候选 | `balanced_mid_early_htf_projection_002` |
| Auxiliary objectives / 辅助目标 | Mid HTF, full radius, weight 1.00; early-outer HTF, radius 0.80–1.00, weight 0.15 |
| Projection strength / 投影强度 | 0.02 |
| Seeds and updates / 种子与更新 | Three seeds, 120 updates per branch, six branches |
| Protected objectives / 保护目标 | Base joint loss and entry-field loss |
| Solver calls / 求解器调用 | 0 |

The first wrapper attempt stopped before the first training step because a protocol function was recursively patched. The failure was recorded in [failure.json](../evidence/local_studies/hro_htf_boundary_balanced_20261128_r1/failure.json). The repaired run used a new r2 output directory and completed normally.

第一次包装器尝试在首个训练步骤前因协议函数递归修补而停止。[failure.json](../evidence/local_studies/hro_htf_boundary_balanced_20261128_r1/failure.json) 记录了该失败。修复后使用新的 r2 输出目录完成了正式筛选。

## Aggregate internal metrics / 内部汇总指标

Positive changes are regressions. Values are three-seed means on the internal validation split.

正变化表示退步。数值为内部验证划分上的三种子均值。

| Metric / 指标 | Matched control | Balanced candidate | Change / 变化 |
|---|---:|---:|---:|
| State SMA RMSE / 状态 SMA | 0.506810 K | 0.505967 K | −0.17% |
| State HTF2 RMSE / 状态 HTF2 | 0.185239 K | 0.184656 K | −0.32% |
| State HTF4 RMSE / 状态 HTF4 | 0.162163 K | 0.163755 K | +0.98% |
| Combined future field / 综合未来场 | 0.751209 K | 0.750282 K | −0.12% |
| HTF entry field / HTF 入口场 | 0.198964 K | 0.202344 K | +1.70% |
| Early-outer HTF / 早段外侧 HTF | 1.756653 K | 1.730651 K | −1.48% |
| Mid HTF, all radius / 中段 HTF 全径向 | 0.272789 K | 0.271524 K | −0.46% |
| Mid HTF, outer radius / 中段 HTF 外侧 | 0.398359 K | 0.399349 K | +0.25% |

The candidate passed the state limits and the early-outer gate. It failed the per-material entry gate, the per-seed mid-HTF gate and the material-stratified future-field gate. The Parameter 2 entry HTF mean increased by 1.75%, and its mid-outer HTF mean increased by 1.15%. The maximum mean state regression was 0.98%, below the 5% limit.

候选通过状态限制和早段外侧门禁。它未通过逐材料入口门禁、逐种子中段 HTF 门禁和材料分层未来场门禁。Parameter 2 的 HTF 入口均值上升 1.75%，中段外侧 HTF 均值上升 1.15%。最大状态均值退步为 0.98%，低于 5% 限制。

## Decision / 决策

The balanced candidate was not selected or promoted. The historical test cohort remained closed. Exact replay recomputed all six branch validations with zero difference.

该平衡候选未被选择，也未晋级。历史测试工况保持关闭。六个分支的验证结果均完成精确回放，最大差异为 0。

The low-weight early objective reduced the early-outer error, but it shifted the trade-off toward the Parameter 2 entry and outer-mid regions. The result does not support changing the default checkpoint. It supplies a controlled negative result for future boundary-aware objective design.

低权重早段目标降低了早段外侧误差，但取舍转移到 Parameter 2 入口和中段外侧区域。该结果不支持更换默认检查点，并为后续边界感知目标设计提供受控负面证据。

## Evidence / 证据

- [Screen summary](../evidence/local_studies/hro_htf_boundary_balanced_20261128_r2/summary.json)
- [Screen protocol](../evidence/local_studies/hro_htf_boundary_balanced_20261128_r2/protocol.json)
- [Repaired runner](../examples/hro_htf_boundary_balanced_screen.py)

## 证据

- [筛选汇总](../evidence/local_studies/hro_htf_boundary_balanced_20261128_r2/summary.json)
- [筛选协议](../evidence/local_studies/hro_htf_boundary_balanced_20261128_r2/protocol.json)
- [修复后的运行脚本](../examples/hro_htf_boundary_balanced_screen.py)
