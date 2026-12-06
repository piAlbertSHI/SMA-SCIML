# HRO late-time profile results / HRO 后期时间权重结果

The late-time profile stage tested global and SMA-only temporal weighting under the protected-state gates. The protocol used the fixed six-case fit split, two validation cases and three seeds.

后期时间权重阶段在状态保护门禁下测试了全通道和 SMA-only 时间权重。协议使用固定的 6 个拟合工况、2 个验证工况和 3 个种子。

## Screening / 筛选

| Candidate / 候选 | Late SMA change / 后期 SMA 变化 | State and entry gates / 状态与入口门 | Material field gate / 材料场门 | Decision / 决策 |
|---|---:|---|---|---|
| Global light | −5.7% | Pass | Fail | Reject |
| Global moderate | −10.2% | Pass | Fail | Reject |
| SMA-only micro | −6.3% | Pass | Pass | Pass |
| SMA-only small | **−8.7%** | Pass | Pass | Selected |
| SMA-only moderate | −22.7% | Pass | Fail | Reject |

The selected profile uses `late_time_weight = 0.15` with channel weights `[1, 0]`, so the late profile is applied to the SMA field channel. HTF remains supervised by the base field objective.

选定方案使用 `late_time_weight = 0.15` 和通道权重 `[1, 0]`，后期权重只作用于 SMA 场通道。HTF 继续由基础场目标监督。

## Confirmation / 确认

The selected profile was confirmed with three seeds and 200 updates.

选定方案使用 3 个种子和 200 次更新完成确认。

- SMA entry RMSE **0.621 K**
- HTF entry RMSE **0.203 K**
- SMA future-field RMSE **0.654 K**
- HTF future-field RMSE **0.725 K**
- Combined future-field RMSE **0.689 K**
- Late SMA validation RMSE **0.753 K**
- Exact replay maximum difference **0**

## Strict post-selection audit / 严格选择后审计

The existing two-case Cycle 3 · Cooling stage audit produced SMA field RMSE **1.516 K** and HTF field RMSE **0.827 K**. The preceding protected-state checkpoint produced **1.523 K** and **0.817 K**. The formal reference produced **1.600 K** and **0.775 K**.

在已有两个 Cycle 3 · Cooling stage 工况上的审计得到 SMA 场 RMSE **1.516 K**、HTF 场 RMSE **0.827 K**。前一状态保护检查点为 **1.523 K** 和 **0.817 K**。形式参考为 **1.600 K** 和 **0.775 K**。

The SMA-late objective passes the internal and confirmation gates. The HTF value is about **0.010 K** higher than the preceding protected-state checkpoint. The late profile is retained as a specialized research checkpoint. The public all-channel default remains the protected-state reference.

SMA 后段目标通过了内部和确认门禁。HTF 相对于前一状态保护检查点高约 **0.010 K**。后期方案保留为专项研究检查点，公共全通道默认继续使用状态保护参考。

The sealed four-case post-selection audit keeps the same decision boundary. On the two fixed third-cycle cases, the selected profile gives Cycle 3 · Cooling stage SMA field RMSE **1.516 K** and HTF field RMSE **0.827 K** across three seeds. The Parameter 1 case averages **1.439 K** SMA and **0.573 K** HTF, while the Parameter 2 case averages **1.576 K** SMA and **1.018 K** HTF. The Parameter 2 HTF spread is the dominant remaining third-cycle field error. These scores are reported after selection and were not used to promote the profile to the public default.

选择后四工况审计保持同一决策边界。在两个固定第三循环工况上，选定方案的 Cycle 3 · Cooling stage SMA 场 RMSE 为 **1.516 K**，HTF 场 RMSE 为 **0.827 K**，统计 3 个种子。Parameter 1 工况平均为 **1.439 K** SMA 和 **0.573 K** HTF，Parameter 2 工况平均为 **1.576 K** SMA 和 **1.018 K** HTF。Parameter 2 的 HTF 离散度仍是第三循环场误差的主要来源。这些结果在候选选择后计算，没有用于将该方案提升为公共默认。

The HTF propagation diagnostic finds strong descriptive co-variation between Cycle 3 · Cooling stage HTF field error and HTF2/HTF4 state errors across the six seed–material rows. The pooled correlations are **0.968** for HTF2 and **0.934** for HTF4. Memory correlation is material-dependent and reverses sign between Parameter 1 and Parameter 2, so memory is retained as a diagnostic variable rather than a causal explanation.

HTF 传播诊断显示，在 6 个种子—材料行上，Cycle 3 · Cooling stage HTF 场误差与 HTF2/HTF4 状态误差存在较强描述性共变。合并相关系数分别为 **0.968** 和 **0.934**。记忆相关性随材料改变符号，因此记忆只作为诊断变量保留，不能作为因果解释。

## Late-time profile re-screen / 后期时间权重复筛

The next fixed-budget screen repeated the protected-state control, light and moderate global late-time weights with the same six-case fit split, two internal validation cases, three seeds and 120 updates per seed. Both weighted candidates improved late SMA RMSE while preserving the state and entry gates, but neither preserved the material-stratified future-field gate. The light candidate changed late SMA RMSE by **−5.7%** and the moderate candidate by **−10.2%**. Their Parameter 1 combined future-field RMSE increased from **0.661 K** to **0.666 K** and **0.673 K**, while Parameter 2 improved from **1.054 K** to **1.045 K** and **1.037 K**. The shared gate requires both materials to be non-regressive, so both candidates are rejected and no new default is promoted.

下一轮固定预算复筛使用相同的 6 工况拟合划分、2 个内部验证工况、3 个种子和每种子 120 次更新，对照状态保护控制、轻量和中等全局后期权重。两个加权候选都降低了后期 SMA 误差并保持状态与入口门，但都未保持材料分层未来场门。轻量候选使后期 SMA RMSE 变化 **−5.7%**，中等候选变化 **−10.2%**。Parameter 1 综合未来场 RMSE 从 **0.661 K** 增至 **0.666 K** 和 **0.673 K**，Parameter 2 则从 **1.054 K** 降至 **1.045 K** 和 **1.037 K**。严格门要求两种材料均不退步，因此两种候选均拒绝，不提升新的默认方案。

## Material-balanced repair screen / 材料平衡修复筛选

To address the Parameter 1 trade-off, a second low-cost screen kept the late-time weights and reduced the Parameter 1 HTF channel emphasis while retaining the Parameter 2 setting. The original training process completed all nine candidate fits but stopped during aggregation because the shared gate expected a control key that was absent from this candidate set. A deterministic repair replayed all nine candidate checkpoints and three same-split control checkpoints, then applied the unchanged gates. The three candidates had maximum state regressions of **5.42%**, **6.67%** and **5.28%**, and their late SMA errors increased by **8.5%**, **11.6%** and **3.4%**. All candidates failed state, entry or late-SMA gates and none was promoted.

为处理 Parameter 1 取舍，第二轮低成本筛选保留后期时间权重，同时降低 Parameter 1 的 HTF 通道强调，并保留 Parameter 2 设置。原训练过程完成了 9 个候选拟合，但在汇总阶段因共享门函数缺少控制候选键而停止。修复审计重放 9 个候选检查点和 3 个同划分控制检查点，再应用未改变的严格门。三个候选的最大状态回归分别为 **5.42%**、**6.67%** 和 **5.28%**，后期 SMA 误差分别上升 **8.5%**、**11.6%** 和 **3.4%**。所有候选均未通过状态、入口或后期 SMA 门，没有候选晋级。

The screening implementation now checks for the protected-state control candidate before creating an output directory or fitting checkpoints. The material-balanced protocol declares this reference explicitly, so the previous aggregation failure cannot consume a full fitting budget again.

筛选实现现在会在创建输出目录和拟合检查点之前检查是否声明状态保护对照候选。材料平衡协议已显式声明该参考，因此之前的汇总错误不会再次消耗完整拟合预算。

## Failure attribution / 失败归因

The saved global late-time candidates were replayed on the same two-case internal validation split. The light candidate reduced late SMA RMSE by **6.7%** for Parameter 1 and **5.6%** for Parameter 2, while its HTF future-field RMSE increased by **2.2%** and **1.7%**. The moderate candidate reduced late SMA RMSE by **11.2%** and **10.0%**, while HTF future-field RMSE increased by **4.1%** and **2.9%**. The positive HTF deltas are concentrated in the first normalized-time bin, with the largest Parameter 2 increases at the entry-side radial bins. The SMA reductions concentrate in the late-time radial bands. This shared-objective trade-off prevents either global candidate from satisfying the material-stratified gate.

同一两个内部验证工况上的回放显示，轻量全局后期权重使 Parameter 1 和 Parameter 2 的 SMA 后段 RMSE 分别下降 **6.7%** 和 **5.6%**，但 HTF 未来场 RMSE 分别上升 **2.2%** 和 **1.7%**。中等权重使 SMA 后段分别下降 **11.2%** 和 **10.0%**，但 HTF 未来场分别上升 **4.1%** 和 **2.9%**。HTF 正误差主要集中在归一化时间的第一段，Parameter 2 的最大增加位于入口侧径向区间。SMA 的下降主要集中在后段径向带。这一共享目标的取舍使两个全局候选都无法满足材料分层门。

![Global late-time profile failure attribution](../assets/research_v1/hro_temporal_profile_failure_attribution.png)

The machine-readable replay is stored in [hro_temporal_profile_failure_attribution_20261127_r2/audit.json](../evidence/local_studies/hro_temporal_profile_failure_attribution_20261127_r2/audit.json). The diagnostic uses zero fresh training calls and zero fresh solver calls. The strict gate remains unchanged, and no global late-time candidate is promoted.

机器可读回放记录在 [hro_temporal_profile_failure_attribution_20261127_r2/audit.json](../evidence/local_studies/hro_temporal_profile_failure_attribution_20261127_r2/audit.json)。该诊断没有新增训练调用和物理求解调用。严格门保持不变，没有全局后期时间候选晋级。

## HTF-entry anchor follow-up / HTF 入口锚定复试

An exploratory one-seed screen combined SMA-only late weighting with an HTF early-time anchor. The micro and small settings reduced late SMA error by **3.7%** and **0.3%**, while their maximum state regressions were **28.1%** and **15.7%**. A second tiny setting reduced late SMA error by **16.9%**, but its maximum state regression reached **32.3%**. Every entry-anchored candidate failed the state, entry or material gate. The three-seed promotion stage was therefore not started.

一次探索性单种子筛选将只作用于 SMA 的后段权重与 HTF 早期时间锚定结合。micro 和 small 设置使 SMA 后段误差分别下降 **3.7%** 和 **0.3%**，但最大状态退步分别达到 **28.1%** 和 **15.7%**。第二个 tiny 设置使 SMA 后段误差下降 **16.9%**，但最大状态退步达到 **32.3%**。所有入口锚定候选均未通过状态、入口或材料门，因此没有进入三种子晋级阶段。

The replay is recorded in [hro_temporal_entry_anchor_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_entry_anchor_screen_20261127_r1/audit.json). It contains five fresh training calls and zero physical solver calls. The result rejects entry weighting as a low-cost repair for the current HTF spike under the protected-state gates.

回放记录在 [hro_temporal_entry_anchor_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_entry_anchor_screen_20261127_r1/audit.json)。该审计包含 5 次新增训练调用和 0 次物理求解调用。在状态保护门下，入口加权不能作为当前 HTF 尖峰的低成本修复。

## Staged late-time follow-up / 分阶段后期时间复试

The next screen delayed SMA-only late weighting until the final 40% of updates. The staged light candidate reduced late SMA RMSE by **2.7%**, kept the maximum state regression at **1.4%** and preserved the material-field gate. The stronger staged candidate reduced late SMA RMSE by **3.9%** with a **2.1%** maximum state regression. A staged SMA-entry variant reduced late SMA RMSE by **6.7%** with a **1.2%** maximum state regression and preserved the material-field gate. All staged variants increased the SMA entry RMSE, so the strict entry gate rejected them. The staged objective is retained as a candidate for a future three-seed run after the entry constraint is redesigned.

下一轮筛选将只作用于 SMA 的后期权重延迟到最后 **40%** 更新。分阶段轻量候选使 SMA 后段 RMSE 下降 **2.7%**，最大状态退步为 **1.4%**，并保持材料场门。更强的分阶段候选使 SMA 后段下降 **3.9%**，最大状态退步为 **2.1%**。分阶段 SMA 入口候选使 SMA 后段下降 **6.7%**，最大状态退步为 **1.2%**，并保持材料场门。所有分阶段候选都使 SMA 入口 RMSE 增加，因此严格入口门拒绝这些候选。分阶段目标保留为后续候选，下一次需要先重新设计入口约束，再进行三种子运行。

The four exploratory replays are bound in [hro_temporal_staged_late_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_staged_late_screen_20261127_r1/audit.json). They contain 14 fresh training calls and zero physical solver calls. No staged candidate is promoted.

四次探索性回放统一记录在 [hro_temporal_staged_late_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_staged_late_screen_20261127_r1/audit.json)。这些运行包含 14 次新增训练调用和 0 次物理求解调用。没有分阶段候选晋级。

## HTF-only late profile follow-up / HTF 专项后段复试

A low-cost follow-up applied `late_time_weight = 0.10` only to the HTF channel, combined with fluid-weighted supervision `[1, 2]`, entry weighting and spatial jitter. It used the same six-case fit split, three seeds and 120 updates per seed. The candidate replayed exactly, but its Cycle 3 · Cooling stage field RMSE rose from **1.600 to 1.841 K** for SMA and from **0.775 to 0.928 K** for HTF. The HTF Cycle 3 · Cooling stage state block also regressed by **12.7%**. The candidate is rejected and the protected-state reference remains the public all-channel default.

一次低成本复试将 `late_time_weight = 0.10` 只作用于 HTF 通道，同时使用流体权重 `[1, 2]`、入口权重和空间抖动。复试使用相同的 6 工况拟合划分、3 个种子和每种子 120 次更新。候选检查点精确回放，但 Cycle 3 · Cooling stage SMA 场 RMSE 从 **1.600 K** 增至 **1.841 K**，HTF 从 **0.775 K** 增至 **0.928 K**。HTF Cycle 3 · Cooling stage 状态块也退步 **12.7%**。该候选被拒绝，公共全通道默认继续使用状态保护参考。

## Material-conditional time-gate screen / 材料条件时间门筛选

The follow-up applied the late profile only to Parameter 2 samples, with Parameter 1 samples assigned zero late-time emphasis. It used the fixed six-case fit split, two internal validation cases, three seeds and 120 updates per seed. Both candidates preserved the state, entry and seed-wise late-SMA gates. Late SMA RMSE fell by **4.2%** and **7.5%**. Parameter 2 combined future-field RMSE fell from **1.054 K** to **1.045 K** and **1.037 K**, while Parameter 1 rose from **0.661 K** to **0.662 K** and **0.664 K**. The strict material gate rejects both candidates because Parameter 1 regressed. No candidate is promoted.

后续筛选只对 Parameter 2 样本应用后期时间权重，并将 Parameter 1 样本的后期强调设为零。协议使用固定的 6 个拟合工况、2 个内部验证工况、3 个种子和每种子 120 次更新。两个候选均通过状态、入口和逐种子后期 SMA 门。后期 SMA RMSE 分别下降 **4.2%** 和 **7.5%**。Parameter 2 综合未来场 RMSE 从 **1.054 K** 降至 **1.045 K** 和 **1.037 K**，Parameter 1 则从 **0.661 K** 升至 **0.662 K** 和 **0.664 K**。严格材料门因 Parameter 1 退步而拒绝两个候选，没有方案晋级。

The machine-readable audit is stored in [hro_temporal_material_time_gate_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_material_time_gate_screen_20261127_r1/audit.json). It records 9 fresh training calls, zero fresh solver calls and no sealed-test access.

机器可读审计记录在 [hro_temporal_material_time_gate_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_material_time_gate_screen_20261127_r1/audit.json)，包含 9 次新增训练调用、0 次物理求解调用，且未访问封存测试集。

## Additive late-SMA objective / 后段 SMA 加性辅助目标

Unlike the preceding temporal reweighting, this experiment added a separately normalized SMA-only loss for Parameter 2 samples at normalized times above 0.5. The base field and spatial-gradient objectives were unchanged. It used the same six fit cases, two internal validation cases, three seeds and 120 updates per seed. The light and moderate auxiliary coefficients were 0.05 and 0.10.

The late-SMA validation RMSE fell from **1.051 K** in the control to **0.945 K** (**10.1%**) and **0.870 K** (**17.3%**); both candidates improved all three seeds. State-block regression remained below **1.7%**. However, SMA entry RMSE rose from **0.6717 K** to **0.6780 K** for both candidates, so neither passed the no-regression entry gate. The moderate candidate also increased Parameter 1 combined future-field RMSE from **0.6610 K** to **0.6627 K** (**0.25%**). Neither candidate is promoted. These are two-cycle internal-validation results, not evidence of third-cycle improvement.

与前一轮时间重加权不同，本实验对 Parameter 2 样本在归一化时间大于 0.5 的 SMA 场添加独立归一化损失，基础场损失和空间梯度损失保持不变。协议使用相同的 6 个拟合工况、2 个内部验证工况、3 个种子和每种子 120 次更新；轻量和中等辅助权重分别为 0.05 和 0.10。

后段 SMA 验证 RMSE 从对照组的 **1.051 K** 降至 **0.945 K**（**10.1%**）和 **0.870 K**（**17.3%**），两个候选在 3 个种子上均有改善；状态块最大退步低于 **1.7%**。但 SMA 入口 RMSE 从 **0.6717 K** 升至 **0.6780 K**，两个候选均未通过入口不退步门。中等候选还使 Parameter 1 综合未来场 RMSE 从 **0.6610 K** 升至 **0.6627 K**（**0.25%**）。因此没有候选晋级。以上仅为两循环内部验证结果，不能作为第三循环改善的证据。

The source-bound audit is [hro_temporal_material_additive_sma_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_material_additive_sma_screen_20261127_r1/audit.json); the run summary and checkpoints are in [the experiment directory](../evidence/experiments/hro_temporal_material_additive_sma_screen_20261127_r1/summary.json). The audit records 9 training calls, zero physical-solver calls, exact replay of all 9 checkpoints and no sealed-test access.

带源码哈希的审计记录见 [hro_temporal_material_additive_sma_screen_20261127_r1/audit.json](../evidence/local_studies/hro_temporal_material_additive_sma_screen_20261127_r1/audit.json)；运行汇总和检查点保存在[实验目录](../evidence/experiments/hro_temporal_material_additive_sma_screen_20261127_r1/summary.json)。审计记录 9 次训练、0 次物理求解、9 个检查点精确回放，且未访问封存测试集。

## Evidence / 证据

- [Temporal-channel readiness](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/readiness.json)
- [Screening summary](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/screening_summary.json)
- [Confirmation summary](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/confirmation_summary.json)
- [Third-cycle audit](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/test_audit.json)
- [HTF propagation diagnostic](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/htf_propagation_diagnostic.json)
- [HTF late-light negative result](../evidence/local_studies/hro_temporal_htf_late_light_20261124/summary.json)
- [HTF propagation report](HRO_HTF_PROPAGATION_DIAGNOSTIC.md)
- [Sealed post-selection audit](../evidence/local_studies/hro_temporal_channel_postselection_20261125/summary.json)
- [Late-time profile re-screen](../evidence/local_studies/hro_temporal_profile_screening_20261126_r1/audit.json)
- [Material-balanced repair screen](../evidence/local_studies/hro_material_balanced_late_screen_20261126_r1/audit.json)
- [Material-conditional time-gate screen](../evidence/local_studies/hro_temporal_material_time_gate_screen_20261127_r1/audit.json)
- [Additive late-SMA objective screen](../evidence/local_studies/hro_temporal_material_additive_sma_screen_20261127_r1/audit.json)
