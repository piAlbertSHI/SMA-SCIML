# Matched mid-time HTF continuation screen / 匹配中段 HTF 续训筛选

该筛选检验全径向中段 HTF 辅助目标能否降低第三循环相关的中段误差，同时保持入口、早段外侧、状态块和材料分层未来场指标。控制分支与候选分支从每个种子的同一 `composite_projection_010` 检查点、优化器状态和随机状态开始，使用同一采样序列。

This screen tested whether an all-radius mid-time HTF auxiliary objective could reduce mid-window error while preserving entry, early-outer, state-block and material-stratified future-field metrics. The control and candidate branches started from the same `composite_projection_010` checkpoint, optimizer state and random state for each seed, with identical sampling sequences.

## Protocol / 协议

| Item / 项目 | Setting / 设置 |
|---|---|
| Source / 来源 | `composite_projection_010` from the existing-data composite run |
| Seeds / 种子 | 20261121, 20261122, 20261123 |
| Branches / 分支 | Matched continuation control and `matched_mid_htf_projection_002` |
| Auxiliary target / 辅助目标 | `Cycle 2 · Cooling stage`, HTF, all materials, normalized time 0.20–0.60, full radius |
| Strength / 强度 | 0.02 for the candidate and 0 for the matched control |
| Updates / 更新 | 120 per branch, six branches in total |
| Protected objectives / 保护目标 | Base joint loss and entry-field loss |
| Data boundary / 数据边界 | Existing six-case fit and two-case internal validation split |
| Solver calls / 求解器调用 | 0 |

## Aggregate internal metrics / 内部汇总指标

Positive changes are regressions. Values are three-seed means on the internal validation split.

正变化表示退步。数值为内部验证划分上的三种子均值。

| Metric / 指标 | Matched control | Mid-HTF candidate | Change / 变化 |
|---|---:|---:|---:|
| State SMA RMSE / 状态 SMA | 0.506810 K | 0.506631 K | −0.04% |
| State HTF2 RMSE / 状态 HTF2 | 0.185239 K | 0.185169 K | −0.04% |
| Future SMA field / 未来 SMA 场 | 0.735166 K | 0.734864 K | −0.04% |
| Future HTF field / 未来 HTF 场 | 0.767252 K | 0.766538 K | −0.09% |
| Combined future field / 综合未来场 | 0.751209 K | 0.750701 K | −0.07% |
| HTF entry field / HTF 入口场 | 0.198964 K | 0.199358 K | +0.20% |
| Early-outer HTF / 早段外侧 HTF | 1.756653 K | 1.765256 K | +0.49% |
| Mid HTF, all radius / 中段 HTF 全径向 | 0.272789 K | 0.260028 K | −4.67% |
| Mid HTF, outer radius / 中段 HTF 外侧 | 0.398359 K | 0.374737 K | −5.93% |

The candidate's largest mean state-block regression was 0.135%, and every seed stayed within the 5% state limit. The mid-window HTF gates passed for all materials and seeds. Entry, early-outer and material-stratified future-field gates failed because small seed-level regressions remained.

候选的最大状态块均值退步为 0.135%，每个种子均满足 5% 状态限制。中段 HTF 门禁在所有材料和种子上通过。入口、早段外侧和材料分层未来场门禁因仍存在小幅种子级退步而失败。

## Decision / 决策

The candidate was not selected and was not promoted. The internal test cohort was not opened. Exact replay recomputed all six branch validations with zero difference, and the screen recorded zero physical-solver calls.

候选未被选择，也未晋级。该实验没有打开历史测试工况。六个分支的验证结果均完成精确回放，最大差异为 0，实验记录的物理求解器调用为 0。

The result supports a limited conclusion. A full-radius mid-time HTF objective is aligned with the targeted mid-window metric, but its small entry and early-outer regressions prevent it from becoming a default continuation. The checkpoint remains a negative internal result and a reference for a future boundary-protected objective.

该结果支持有限结论。全径向中段 HTF 目标与目标中段指标方向一致，但入口和早段外侧的轻微退步使其不能成为默认续训方案。该检查点保留为内部负面结果，并作为后续边界保护目标的对照。

## Evidence / 证据

- [Screen summary](../evidence/local_studies/hro_htf_mid_matched_20261128_r1/summary.json)
- [Protocol](../evidence/local_studies/hro_htf_mid_matched_20261128_r1/protocol.json)
- [Post-selection replay](../examples/audit_hro_htf_mid_matched_postselection.py) remains unopened because no candidate passed the internal selection gates.

## 证据

- [筛选汇总](../evidence/local_studies/hro_htf_mid_matched_20261128_r1/summary.json)
- [实验协议](../evidence/local_studies/hro_htf_mid_matched_20261128_r1/protocol.json)
- [选择后回放](../examples/audit_hro_htf_mid_matched_postselection.py) 因没有候选通过内部门禁而未开启。
