# Parameter 1 Cooling stage SMA Protected Screen (2026-12-03)

## Purpose / 目的

This screen tested whether a small late-stage SMA auxiliary objective for
**Parameter 1** could reduce the known Cycle 2 · Cooling stage late-time error without reopening
entry, state, future-field, or **Parameter 2** protection gates. It reused the
existing composite continuation checkpoint and archived fields. No physical
simulation was run.

本轮筛选检验针对 **Parameter 1** 的冷却阶段 SMA 后段辅助目标，能否降低已知的
Cycle 2 · Cooling stage 后段误差，同时不重新打开入口、状态、后续场和 **Parameter 2** 保护门。
实验复用已有复合续接检查点和归档场数据，未运行新的物理仿真。

## Protocol / 协议

- Control plus two protected strengths: **0.02** and **0.05**.
- Three seeds: 20261121, 20261122 and 20261123.
- **120 continuation updates per branch**, material-stratified batches.
- Six archived fitting cases and two validation cases; no sealed test cases opened.
- Nine checkpoints were replayed exactly after the run.
- Physical solver calls: **0**.

## Aggregate result / 汇总结果

Values are mean RMSE in K. Percentages are relative to the matched control;
negative values mean lower error.

| Branch | Parameter 1 late SMA | Parameter 2 late SMA | SMA entry | HTF entry | SMA future | HTF future | Combined future |
|---|---:|---:|---:|---:|---:|---:|---:|
| Matched control | 0.4137 | 1.2760 | 0.6329 | 0.2248 | 0.7140 | 0.7513 | 0.7326 |
| Strength 0.02 | 0.3859 (**−6.72%**) | 1.2829 (**+0.54%**) | 0.6325 (**−0.06%**) | 0.2242 (**−0.27%**) | 0.7133 (**−0.10%**) | 0.7520 (**+0.09%**) | 0.7326 (**−0.002%**) |
| Strength 0.05 | 0.3655 (**−11.66%**) | 1.2884 (**+0.97%**) | 0.6323 (**−0.10%**) | 0.2234 (**−0.60%**) | 0.7130 (**−0.14%**) | 0.7526 (**+0.17%**) | 0.7328 (**+0.02%**) |

## Gate outcome / 门禁结果

Neither candidate was promoted. Both strengths preserved the aggregate state
blocks and the Parameter 1 late-SMA proxy, but both failed the registered
per-seed entry gate, material-future gate and Parameter 2 late-SMA protection
gate. The stronger auxiliary term produced a larger Parameter 1 proxy gain,
but also increased the Parameter 2 late-SMA error and slightly increased HTF
future error.

两个候选均未晋级。两种强度都保持了汇总状态块和 Parameter 1 后段 SMA 代理，
但均未通过逐种子入口门、材料后续场门和 Parameter 2 后段 SMA 保护门。更强的
辅助项带来更大的 Parameter 1 代理收益，同时增加了 Parameter 2 后段 SMA 误差，
并使 HTF 后续场误差轻微上升。

## Verification / 复核

The saved verification completed with:

- 9 checkpoint replays;
- recomputed scores;
- 0 fresh physical-solver calls;
- no sealed test-case access;
- exact replay for every branch and seed.

保存结果的复核已完成：

- 9 个检查点重放；
- 指标重新计算；
- 0 次新的物理求解器调用；
- 未打开封存测试工况；
- 所有分支和种子均精确回放。

## Decision / 决策

The experiment is retained as a negative control and diagnostic result. The
state-protected reference remains the default research checkpoint. The result
supports a representation-level or isolated readout design for the next
low-cost study, with the same entry, future-field and cross-parameter gates
registered before training. It does not support a universal Parameter 1
late-SMA update.

本实验作为负面对照和诊断结果保留。状态保护参考继续作为默认研究检查点。下一
轮低成本工作应转向表示层或隔离读出设计，并在训练前继续登记相同的入口、后续场
和跨参数集门禁。本结果不支持全面替换模型中的 Parameter 1 后段 SMA 更新。

## Evidence / 证据

- Protocol: `evidence/local_studies/hro_parameter1_stage4_sma_protected_20261203_r1/protocol.json`
- Summary: `evidence/local_studies/hro_parameter1_stage4_sma_protected_20261203_r1/summary.json`
- Verification: rerun with `python -m examples.hro_parameter1_stage4_sma_protected_screen --output evidence/local_studies/hro_parameter1_stage4_sma_protected_20261203_r1 --verify-only`

