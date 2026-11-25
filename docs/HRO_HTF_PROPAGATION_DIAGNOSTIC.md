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
