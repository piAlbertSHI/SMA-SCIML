# HRO HTF propagation diagnostic / HRO HTF 误差传播诊断

The selected late-profile checkpoint was audited on the two existing third-cycle cases and three seeds. The diagnostic relates Cycle 3 · Cooling stage HTF field error to the HTF2/HTF4 state errors and the memory block. It is descriptive over six seed–material rows.

对选定后期方案在已有两个第三循环工况和 3 个种子上进行审计。诊断比较 Cycle 3 · Cooling stage HTF 场误差与 HTF2/HTF4 状态误差及记忆块误差，样本为 6 个种子—材料行，属于描述性分析。

## Pooled co-variation / 合并共变

| Predictor / 变量 | Correlation with HTF field error / 与 HTF 场误差相关 |
|---|---:|
| HTF2 state error / HTF2 状态误差 | 0.968 |
| HTF4 state error / HTF4 状态误差 | 0.934 |
| Memory block error / 记忆块误差 | −0.912 |

The memory correlation changes sign by material. It is positive for Parameter 1 and negative for Parameter 2. The HTF2 and HTF4 relations remain positive in the pooled rows. These values identify co-varying error blocks and do not establish causal attribution or an energy balance.

记忆相关性按材料变号。Parameter 1 为正，Parameter 2 为负。HTF2 和 HTF4 在合并行上保持正相关。这些数值用于定位共变误差块，不能作为因果归因或能量闭合证据。

## Decision / 决策

The late SMA profile remains a specialized research checkpoint. The public all-channel default remains the protected-state reference because the post-selection HTF field is about 0.010 K higher than the preceding protected-state checkpoint.

后期 SMA 方案继续作为专项研究检查点。由于选择后 HTF 场相对于前一状态保护检查点高约 0.010 K，公共全通道默认继续使用状态保护参考。

The machine-readable rows and correlations are stored in [htf_propagation_diagnostic.json](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/htf_propagation_diagnostic.json).

## Ensemble time–radius follow-up / 集成时间—径向后续诊断

A read-only audit of the selected fluid-separated ensemble and the protected-state control first exposed a channel-accounting issue. The original time-radius script computed its late-time RMSE over both stored field channels (SMA and HTF). Its historical values, **1.028 to 0.998 K** for Parameter 1 and **1.879 to 1.718 K** for Parameter 2, are retained as two-channel aggregates and must not be interpreted as HTF-only errors. The corresponding peak-radius values, **1.720 to 1.756 K** for Parameter 1 and **2.312 to 2.100 K** for Parameter 2, use the same two-channel aggregation.

只读审计发现原时间—径向脚本在计算后段 RMSE 时合并了存储的两个场通道（SMA 和 HTF）。历史数值 Parameter 1 **1.028 降至 0.998 K**、Parameter 2 **1.879 降至 1.718 K** 均保留为双通道汇总值，不应解释为 HTF 单通道误差。对应峰值径向误差 **1.720 变为 1.756 K**（Parameter 1）和 **2.312 降至 2.100 K**（Parameter 2）也使用相同的双通道口径。

A follow-up stage audit explicitly selects channel index 1 from the stored `[SMA, HTF]` order before computing the profile. For the fixed Cycle 3 · Cooling stage test case of each material, the three-checkpoint ensemble's HTF-only late-time RMSE changes from **0.492 to 0.390 K** for Parameter 1 (**−20.8%**) and from **0.938 to 1.057 K** for Parameter 2 (**+12.7%**) when moving from the protected-state control to the fluid-separated ensemble. The maximum time-profile error is at normalized time **0.041** and the maximum radial-profile error at **0.98** for both cases. Thus, the material responses differ: the Parameter 1 reduction does not transfer to Parameter 2. These are two fixed historical test cases, one per material, not independent material-generalization evidence.

后续阶段审计在计算误差剖面前，明确从 `[SMA, HTF]` 存储顺序中选取通道索引 1。对每种材料各自固定的 Cycle 3 · Cooling stage 测试工况，三检查点集成从状态保护对照切换至流体分离集成后，HTF 单通道后段 RMSE 在 Parameter 1 中由 **0.492 降至 0.390 K**（**−20.8%**），在 Parameter 2 中由 **0.938 升至 1.057 K**（**+12.7%**）。两种材料的最大时间剖面误差都在归一化时间 **0.041**，最大径向剖面误差都在 **0.98**。因此材料响应并不一致，Parameter 1 的下降没有转移到 Parameter 2。这是两个固定历史测试工况（每种材料一个）的结果，不构成独立材料泛化证据。

The historical two-channel profiles are in [hro_ensemble_htf_propagation_20261125_r1/summary.json](../evidence/local_studies/hro_ensemble_htf_propagation_20261125_r1/summary.json), and the HTF-only stage profiles are in [hro_htf_stage_propagation_20261126_r2/summary.json](../evidence/local_studies/hro_htf_stage_propagation_20261126_r2/summary.json). The latter was replayed exactly with zero training and solver calls. Neither audit establishes causal memory attribution, energy closure, or independent material/grid generalization.

历史双通道剖面见 [hro_ensemble_htf_propagation_20261125_r1/summary.json](../evidence/local_studies/hro_ensemble_htf_propagation_20261125_r1/summary.json)，HTF 单通道阶段剖面见 [hro_htf_stage_propagation_20261126_r2/summary.json](../evidence/local_studies/hro_htf_stage_propagation_20261126_r2/summary.json)。后者已精确回放，训练调用和求解器调用均为零。两项审计都不能证明记忆模块的因果归因、能量闭合或独立材料/网格泛化。

## Entrance-weight screening / 入口权重筛选

The next low-budget screen added an HTF-only entry-time profile to the fluid-separated decoder. A strong weight of **1.0** increased the maximum state-block regression to **13.0%** and failed the entry and material gates. A light weight of **0.25** passed the one-seed internal safety screen, but its combined future-field RMSE was **1.101 K** versus **1.093 K** for the existing fluid-separated checkpoint, and its late HTF RMSE was **0.747 K** versus **0.740 K**. Neither entry-weight candidate is promoted or confirmed with three seeds.

下一轮低成本筛选在流体分离解码器上增加 HTF-only 入口时间权重。强权重 **1.0** 使最大状态块退步达到 **13.0%**，并未通过入口和材料门。轻权重 **0.25** 通过单种子内部安全筛选，但合并后续场 RMSE 为 **1.101 K**，高于现有流体分离检查点的 **1.093 K**；后段 HTF RMSE 为 **0.747 K**，也高于 **0.740 K**。两个入口权重候选均不晋级，也不进行三种子确认。

The retained negative branches are [strong-entry screening](../evidence/experiments/hro_htf_entry_screening_20261125/summary.json) and [light-entry screening](../evidence/experiments/hro_htf_entry_light_screening_20261125/summary.json).

保留的负面分支见[强入口筛选](../evidence/experiments/hro_htf_entry_screening_20261125/summary.json)和[轻入口筛选](../evidence/experiments/hro_htf_entry_light_screening_20261125/summary.json)。

## Stage-specific fluid head / 分阶段流体头

A stage-specific fluid decoder was screened as an architectural alternative. It reduced the one-seed internal late HTF RMSE to **0.677 K** and the combined future-field RMSE to **1.086 K**, but its maximum state-block regression was **11.0%**. The strict state gate therefore failed, and no three-seed confirmation was started.

分阶段流体解码器作为结构替代方案进行了筛选。它将单种子内部后段 HTF RMSE 降至 **0.677 K**，合并后续场 RMSE 降至 **1.086 K**，但最大状态块退步达到 **11.0%**。因此严格状态门失败，没有启动三种子确认。

The negative architectural branch is [hro_stage_head_screening_20261125/summary.json](../evidence/experiments/hro_stage_head_screening_20261125/summary.json). The shared-path fluid-separated ensemble remains the active research checkpoint.

负面结构分支见 [hro_stage_head_screening_20261125/summary.json](../evidence/experiments/hro_stage_head_screening_20261125/summary.json)。共享路径的流体分离集成继续作为当前研究检查点。

A residual stage-specific variant initialized from the shared fluid path preserved the state gate, but increased the one-seed late SMA error by **0.6%**. It also failed the joint late-SMA gate and was not confirmed.

从共享流体路径初始化的分阶段残差变体保住了状态门，但单种子后段 SMA 误差增加 **0.6%**。它同样未通过联合后段 SMA 门，也未进行确认。

Its retained screening evidence is [hro_stage_residual_screening_20261125/summary.json](../evidence/experiments/hro_stage_residual_screening_20261125/summary.json).

## Residual scale screen / 残差幅度筛选

Three smaller stage-specific residual amplitudes were screened with one seed and 80 updates. Scales **0.05**, **0.10** and **0.15** all preserved the state and entry gates, and each reduced the internal HTF future-field error slightly. Every scale increased late SMA error by **0.12%**, **0.24%** and **0.37%**, respectively, so all failed the strict late-SMA gate. The shared fluid-separated path remains the only promoted branch.

使用 1 个种子和 80 次更新筛选了 3 个更小的分阶段残差幅度。幅度 **0.05**、**0.10** 和 **0.15** 均保住状态门和入口门，内部 HTF 后续场误差有小幅下降。但后段 SMA 误差分别增加 **0.12%**、**0.24%** 和 **0.37%**，全部未通过严格后段 SMA 门。共享流体分离路径仍是唯一晋级分支。

The replayed negative result is [hro_stage_residual_scale_screen_20261126/summary.json](../evidence/experiments/hro_stage_residual_scale_screen_20261126/summary.json). No three-seed confirmation was started.

重放后的负面结果见 [hro_stage_residual_scale_screen_20261126/summary.json](../evidence/experiments/hro_stage_residual_scale_screen_20261126/summary.json)。没有启动三种子确认。

## Late-SMA gradient conflict / 后段 SMA 梯度冲突

A checkpoint-only autograd audit compared the protected-state objective with the Parameter 2 late-SMA objective and each candidate's time-gate increment. For the light and moderate time gates, state-versus-late-SMA gradient cosine means were **−0.241** and **−0.238**, respectively, negative for all three seeds in both candidates. The base-joint-versus-gate-increment means were **−0.277** and **−0.383**, also negative for all three seeds. This is local gradient opposition at nine saved checkpoints, not evidence that a candidate worsens held-out performance or proof of causality. No validation scores or sealed test cases were evaluated; no training updates or solver calls were made, and neither candidate was promoted.

基于检查点的 autograd 审计比较了状态保护目标、Parameter 2 后段 SMA 目标及各候选的时间门增量。轻量和中等时间门的“状态—后段 SMA”梯度余弦均值分别为 **−0.241** 和 **−0.238**，且两种候选均在全部 3 个种子上为负。基础联合目标与时间门增量的余弦均值分别为 **−0.277** 和 **−0.383**，也均在全部 3 个种子上为负。这表示九个已保存检查点处存在局部梯度方向冲突，不代表候选会使留出性能变差，也不构成因果证明。本审计未评估验证分数、未读取封存测试工况、未执行训练更新或求解器调用；两个候选均未晋级。

The machine-readable protocol and results are [protocol.json](../evidence/local_studies/hro_late_sma_gradient_conflict_20261127_r1/protocol.json) and [results.json](../evidence/local_studies/hro_late_sma_gradient_conflict_20261127_r1/results.json); audit status and boundary are recorded in [audit.json](../evidence/local_studies/hro_late_sma_gradient_conflict_20261127_r1/audit.json).

机器可读的实验协议和结果见 [protocol.json](../evidence/local_studies/hro_late_sma_gradient_conflict_20261127_r1/protocol.json) 与 [results.json](../evidence/local_studies/hro_late_sma_gradient_conflict_20261127_r1/results.json)；审计状态和边界见 [audit.json](../evidence/local_studies/hro_late_sma_gradient_conflict_20261127_r1/audit.json)。
