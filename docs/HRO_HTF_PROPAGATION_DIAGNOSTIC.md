# HRO HTF propagation diagnostic / HRO HTF 误差传播诊断

The selected late-profile checkpoint was audited on the two existing third-cycle cases and three seeds. The diagnostic relates c3s4 HTF field error to the HTF2/HTF4 state errors and the memory block. It is descriptive over six seed–material rows.

对选定后期方案在已有两个第三循环工况和 3 个种子上进行审计。诊断比较 c3s4 HTF 场误差与 HTF2/HTF4 状态误差及记忆块误差，样本为 6 个种子—材料行，属于描述性分析。

## Pooled co-variation / 合并共变

| Predictor / 变量 | Correlation with HTF field error / 与 HTF 场误差相关 |
|---|---:|
| HTF2 state error / HTF2 状态误差 | 0.968 |
| HTF4 state error / HTF4 状态误差 | 0.934 |
| Memory block error / 记忆块误差 | −0.912 |

The memory correlation changes sign by material. It is positive for recA and negative for recAS. The HTF2 and HTF4 relations remain positive in the pooled rows. These values identify co-varying error blocks and do not establish causal attribution or an energy balance.

记忆相关性按材料变号。recA 为正，recAS 为负。HTF2 和 HTF4 在合并行上保持正相关。这些数值用于定位共变误差块，不能作为因果归因或能量闭合证据。

## Decision / 决策

The late SMA profile remains a specialized research checkpoint. The public all-channel default remains the protected-state reference because the post-selection HTF field is about 0.010 K higher than the preceding protected-state checkpoint.

后期 SMA 方案继续作为专项研究检查点。由于选择后 HTF 场相对于前一状态保护检查点高约 0.010 K，公共全通道默认继续使用状态保护参考。

The machine-readable rows and correlations are stored in [htf_propagation_diagnostic.json](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/htf_propagation_diagnostic.json).

## Ensemble time–radius follow-up / 集成时间—径向后续诊断

A read-only audit of the selected fluid-separated ensemble and the protected-state control resolves the c3s4 HTF error over the two fixed three-cycle cases. Both materials have their maximum time-profile RMSE at normalized time **0.041**, confirming that the dominant shared feature is an entrance spike. The fluid-separated ensemble reduces the late-time HTF RMSE from **1.028 to 0.998 K** for recA and from **1.879 to 1.718 K** for recAS. Its peak radial error decreases for recAS from **2.312 to 2.100 K**, while the recA peak radial error changes from **1.720 to 1.756 K**.

基于选定的流体分离集成和状态保护对照，对两个固定三循环工况进行了只读 c3s4 HTF 时间—径向审计。两个材料的时间误差峰值都出现在归一化时间 **0.041**，说明主要共同特征是入口尖峰。流体分离集成将 recA 后段 HTF RMSE 从 **1.028 降至 0.998 K**，将 recAS 从 **1.879 降至 1.718 K**。recAS 峰值径向误差从 **2.312 降至 2.100 K**，recA 峰值径向误差从 **1.720 变为 1.756 K**。

The detailed time and radius profiles are in [hro_ensemble_htf_propagation_20261125_r1/summary.json](../evidence/local_studies/hro_ensemble_htf_propagation_20261125_r1/summary.json). The result is a diagnostic over two historical test cases. It does not establish causal memory attribution or independent material/grid generalization.

详细时间和径向曲线见 [hro_ensemble_htf_propagation_20261125_r1/summary.json](../evidence/local_studies/hro_ensemble_htf_propagation_20261125_r1/summary.json)。该结果是两个历史测试工况上的诊断，不能建立记忆模块的因果归因，也不能证明独立材料或网格泛化。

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
