# HRO twelve-hour stage report / HRO 十二小时阶段报告

This report closes the extended local development stage that followed the first internal screen. The work used existing historical snapshots and saved checkpoints. No physical simulation was run and GitHub was not updated.

本报告总结第一次内部筛选后的连续本地开发阶段。工作只使用已有历史快照和保存的检查点，没有运行物理仿真，也没有更新 GitHub。

## Completed work / 已完成工作

### Evidence and protocol

- Fixed the 6-case fit and 2-case material-stratified validation split before each comparison.
- Kept four sealed test cases outside candidate selection.
- Preserved protocols, source hashes, checkpoints, optimizer state, training histories, validation metrics, replay records and negative results.
- Maintained zero fresh solver calls throughout the stage.

### State–field objective

- Added optional normalized state-block weights and transition-stage weights.
- Added an explicit time-zero entry-field term after diagnosing that early-time weighting alone did not supervise the reported entry frame.
- Added optional sample-level material channel weights for a controlled negative experiment.
- Preserved the default equal-block objective and formal checkpoint replay behavior.

### Protected-state screen and confirmation

- Screened 5 candidates with 3 seeds and 160 updates per seed.
- Four candidates passed the internal gates.
- Selected `jitter_fluid2_pareto` with internal combined future-field RMSE **0.776 K** and maximum state-block regression **3.50%**.
- Confirmed the selected recipe with 3 seeds and 200 updates.
- Confirmation internal combined future-field RMSE was **0.694 K**, SMA entry **0.622 K** and HTF entry **0.208 K**.
- All 3 confirmation checkpoints replayed exactly with maximum difference 0.

### Error and boundary analysis

- Post-selection Cycle 3 · Cooling stage audit gave SMA field RMSE **1.523 K** and HTF field RMSE **0.817 K**.
- Material-stage decomposition shows Parameter 2 SMA benefits most at Cycle 3 · Cooling stage, while Parameter 1 HTF and later HTF plateaus remain difficult.
- Temporal decomposition shows Parameter 2 SMA error peaking late and HTF error peaking near the entrance spike.
- Strong material-conditioned HTF weights improved Parameter 2 HTF by 4–5% but reopened state and field gates.
- Refined material weights preserved state safety but produced less than 0.5% Parameter 2 HTF improvement while worsening combined field and entry scores. The branch was rejected.
- Energy boundary audit confirms eight missing contract terms, including realized signed flow, pressure trajectory, port ownership, work, storage convention and independent closure.

## Default decision / 默认方案决策

The protected-state checkpoint is promoted as the current research checkpoint for follow-up work. The public benchmark default remains the state-priority reference because the post-selection HTF trade-off and the energy contract remain open. The material-conditioned branch is recorded as a negative result.

状态保护检查点晋级为后续研究检查点。由于选择后 HTF 取舍和能量契约仍未闭合，公共基准默认继续使用状态优先参考。材料条件分支记录为负面结果。

## Evidence map / 证据索引

| Evidence / 证据 | Location / 位置 |
|---|---|
| Twelve-hour protocol / 十二小时协议 | [HRO_12H_DEVELOPMENT_PLAN.md](HRO_12H_DEVELOPMENT_PLAN.md) |
| State–field model note / 状态—场模型说明 | [HRO_STATE_FIELD_BALANCE.md](HRO_STATE_FIELD_BALANCE.md) |
| Protected-state readiness / 状态保护 readiness | [readiness.json](../evidence/local_studies/hro_protected_state_confirmation_20261123/readiness.json) |
| Third-cycle material diagnostic / 第三循环材料诊断 | [HRO_THIRD_CYCLE_MATERIAL_DIAGNOSTIC.md](HRO_THIRD_CYCLE_MATERIAL_DIAGNOSTIC.md) |
| Temporal diagnostic / 时间误差诊断 | [HRO_THIRD_CYCLE_TEMPORAL_DIAGNOSTIC.md](HRO_THIRD_CYCLE_TEMPORAL_DIAGNOSTIC.md) |
| Material-conditioned negative result / 材料条件负面结果 | [HRO_MATERIAL_CONDITIONED_HTF.md](HRO_MATERIAL_CONDITIONED_HTF.md) |
| Energy boundary / 能量边界 | [HRO_ENERGY_BOUNDARY_AUDIT.md](HRO_ENERGY_BOUNDARY_AUDIT.md) |
| 12-cycle stability / 12 循环稳定性 | [summary.json](../evidence/local_studies/hro_ensemble_long_horizon_20261126_r4/summary.json) |
| Composite-candidate 12-cycle audit / 复合候选 12 循环审计 | [summary.json](../evidence/local_studies/hro_composite_long_horizon_20261127_r3/summary.json) |
| Composite terminal-memory profile / 复合候选终端记忆剖面 | [summary.json](../evidence/local_studies/hro_composite_terminal_profile_20261127_r4/summary.json) |
| Material transfer audit / 材料迁移审计 | [HRO_MATERIAL_TRANSFER_AUDIT.md](HRO_MATERIAL_TRANSFER_AUDIT.md) |
| Operator material stratification / 算子材料分层 | [OPERATOR_MATERIAL_STRATIFIED_AUDIT.md](OPERATOR_MATERIAL_STRATIFIED_AUDIT.md) |
| Boundary-protected HTF continuation / 边界保护 HTF 续训 | [HRO_HTF_MID_BOUNDARY_PROTECTED_RESULTS.md](HRO_HTF_MID_BOUNDARY_PROTECTED_RESULTS.md) |
| Parameter 2-entry-protected HTF continuation / Parameter 2 入口保护 HTF 续训 | [HRO_HTF_MID_PARAMETER2_ENTRY_PROTECTED_RESULTS.md](HRO_HTF_MID_PARAMETER2_ENTRY_PROTECTED_RESULTS.md) |
| Parameter 2-entry weight screen / Parameter 2 入口权重筛选 | [HRO_HTF_MID_PARAMETER2_ENTRY_WEIGHTED_RESULTS.md](HRO_HTF_MID_PARAMETER2_ENTRY_WEIGHTED_RESULTS.md) |
| Material-stratified HTF screens / 材料分层 HTF 筛选 | [HRO_HTF_MATERIAL_STRATIFIED_RESULTS.md](HRO_HTF_MATERIAL_STRATIFIED_RESULTS.md) |
| Cooling stage HTF adapter screens / 冷却阶段 HTF 适配器筛选 | [HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md](HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md) |
| Cooling stage adapter gradient alignment / 冷却阶段适配器梯度对齐 | [results.json](../evidence/local_studies/hro_htf_stage4_adapter_gradient_alignment_20261129_r5/results.json) |
| Future-protected adapter screen / future 保护适配器筛选 | [summary.json](../evidence/local_studies/hro_htf_stage4_material_future_protected_20261129_r2/summary.json) |
| Material-expert cooling stage screen / 材料专家冷却阶段筛选 | [summary.json](../evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1/summary.json) |
| Cycle 3 · Cooling stage expert-head gradient audit / Cycle 3 · Cooling stage 专家头梯度审计 | [results.json](../evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/results.json) |
| Early-outer time-gate audit / 早段外侧时间门控审计 | [results.json](../evidence/local_studies/hro_htf_early_outer_time_gate_20261130_r1/results.json) |
| Current readiness / 当前就绪审计 | [readiness.json](../evidence/local_studies/project_readiness_20261130_r129/readiness.json) |
| Trade-off figure / 权衡图 | [protected_state_tradeoff.svg](../assets/hro_protected_state/protected_state_tradeoff.svg) |
| Temporal figure / 时间图 | [third_cycle_temporal_error.svg](../assets/hro_protected_state/third_cycle_temporal_error.svg) |

## Local Git record / 本地 Git 记录

The stage contains separate local commits for the plan, protected-state objective, confirmation/readiness, material diagnostics, material-conditioned audit, temporal diagnosis and the current WP2–WP4 replay recovery.

本阶段按计划、状态保护目标、确认与 readiness、材料诊断、材料条件审计和时间误差诊断分别形成本地提交。

`3a35868` · `e05fbbe` · `dec356d` · `2b0d352` · `3dc66d3` · `b906f9c` · `bf9db8a`

## Remaining work / 尚未完成

1. Design a staged or representation-level late-time objective that addresses the Parameter 1 trade-off without reopening entry, state or displacement gates.
2. Define an independent energy contract with signed flow, pressure, port ownership, work and storage terms before any field-to-performance claim.
3. Add independent material and independent-grid coverage before changing the public benchmark default.
4. Use a separately approved physical-simulation budget if new trajectories are required.

下一阶段协议已经写入 [next_stage_protocol.json](../evidence/local_studies/hro_12h_development_20261123/next_stage_protocol.json)。

## Continuation after the stage report / 阶段报告后的继续推进

The late-time follow-up was completed after this report was first written. The SMA-only late profile passed its internal gates and three-seed confirmation. It reduced the internal late-SMA error by **8.7%**. The post-selection Cycle 3 · Cooling stage audit gave **1.516 K** SMA field RMSE and **0.827 K** HTF field RMSE. It is retained as a specialized research checkpoint, while the public all-channel default remains the protected-state reference. A later three-seed re-screen of global late-time weights lowered late SMA error by **5.7%** and **10.2%**, but Parameter 1 combined future-field RMSE increased for both candidates. The material-stratified gate therefore rejected both candidates.

## Time-gated HTF residual confirmation / 时间门控 HTF 残差确认

The selected time-gated HTF residual completed a matched three-seed, 200-update
confirmation with the protected-state Reference HRO. Internal combined
future-field RMSE changed from **0.6936 K** to **0.6887 K**. HTF future-field
RMSE improved from **0.7186 K** to **0.7115 K**, while SMA future-field RMSE
improved from **0.6686 K** to **0.6660 K**. The four-case post-selection replay
then gave Cycle 3 · Cooling stage HTF field RMSE **0.8108 K** versus **0.8170 K** for Reference HRO,
but Cycle 3 · Cooling stage SMA field RMSE **1.5366 K** versus **1.5233 K**. The HTF gain is
consistent across seeds, while the SMA change is mixed and worsens in the mean.
The branch remains a research-only HTF propagation study and does not replace
the state-priority public default.

选定的时间门控 HTF 残差已与状态保护 Reference HRO 完成同预算三种子、每种子 200 次更新的确认。
内部合并后续场 RMSE 从 **0.6936 K** 变为 **0.6887 K**。HTF 后续场 RMSE 从 **0.7186 K** 降至
**0.7115 K**，SMA 后续场 RMSE 从 **0.6686 K** 降至 **0.6660 K**。随后在 4 个工况上的选择后回放中，
第三循环·冷却阶段 HTF 场 RMSE 为 **0.8108 K**，Reference HRO 为 **0.8170 K**；SMA 场 RMSE 为
**1.5366 K**，Reference HRO 为 **1.5233 K**。HTF 收益逐种子一致，SMA 变化方向不一致且均值退步。
因此该分支保留为 HTF 传播研究，不替换状态优先公共默认方案。

详细记录见[时间门控 HTF 残差确认报告](HRO_TIME_GATED_RESIDUAL_CONFIRMATION_20261130.md)。

## Cooling stage frozen HTF readout follow-up / 冷却阶段冻结 HTF 读出后续

The next low-cost follow-up isolated a zero-initialized cooling stage fluid residual
head while freezing the state and transition dynamics. The shared adapter reduced
internal Cycle 2 · Cooling stage mid-time HTF error by **32.43%** and **33.32%** at scales 0.10 and
0.20, but failed the material-future and seed-wise mid-time gates. A
material-conditioned two-head adapter reduced the same metric by **32.67%** and
**33.58%**. State and entry remained safe, yet the material-future gate failed
for individual material–seed pairs, so no branch was promoted. Six branches per
screen used 120 updates, zero physical-solver calls and exact checkpoint replay.
The architecture is optional and disabled by default.

下一项低成本后续把辅助更新限制到零初始化的冷却阶段流体残差头，同时冻结状态和转移动力学。共享适配器在
强度 0.10 和 0.20 下使 Cycle 2 · Cooling stage 中段 HTF 内部误差分别降低 **32.43%** 和 **33.32%**，但没有通过
逐材料 future 和逐种子中段门禁。材料条件双头适配器使同一指标降低 **32.67%** 和 **33.58%**。
状态和入口保持安全，但个别材料—种子组合出现 future 退步，因此没有分支晋级。每项筛选均为 6 个分支、
每支 120 次更新、0 次物理求解器调用，并完成 checkpoint 精确回放。新增架构为可选项，默认关闭。

See [HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md](HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md) for the protocol, material-wise diagnostics and preserved failed-run evidence.

详见[HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md](HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md)，其中记录协议、逐材料诊断和保留的失败运行证据。

The corrected gradient audit freezes every parameter except the cooling stage
material-conditioned decoder head. Mean future-versus-Parameter 2-mid cosine values
are **0.387** and **0.472** for adapter scales 0.10 and 0.20. The entry
objective has a null gradient in this head. Parameter 1-versus-Parameter 2-mid cosine values
are **−0.455** and **−0.183**. Adding a material-balanced future term reduced
internal mid-time HTF error by **34.40%** and **34.27%**, but both
future-protected branches failed material-future and seed-wise mid-time gates.
The readout adapter remains a diagnostic extension and the public default is
unchanged.

校正后的梯度审计冻结除冷却阶段材料条件解码头之外的所有参数。适配器强度 0.10 和 0.20 下 future 与 Parameter 2 中段的平均余弦
分别为 **0.387** 和 **0.472**，入口目标在该头上为 null 梯度，Parameter 1 与 Parameter 2 中段余弦分别为 **−0.455** 和 **−0.183**。
加入材料平衡 future 项后，内部中段 HTF 误差分别降低 **34.40%** 和 **34.27%**，但两个 future 保护分支均未通过逐材料
future 和逐种子中段门禁。该读出适配器继续作为诊断扩展，公共默认不变。

随后对材料专家冷却阶段解码头进行了同预算筛选。每种材料使用独立的零初始化专家头，六个分支只训练两个专家头，内部中段 HTF
代理下降 **35.87%/34.67%**，但逐材料 future 和逐种子中段门禁仍失败。选择后 Cycle 3 · Cooling stage 梯度审计显示拟合联合目标与 future 的平均余弦为
**−0.755/−0.748**，早段外侧与 future 为 **−0.530/−0.492**，而 Parameter 1 与 Parameter 2 future 梯度因参数块完全分离而为 0。材料分离解决了
直接跨材料耦合，却没有解决拟合目标与第三循环 future 的冲突。该结构保留为可选诊断扩展，不改变默认模型。

The subsequent material-expert cooling stage screen used one independent zero-
initialized decoder head per material. Six branches trained only the two
expert heads and reduced the internal mid-time HTF proxy by **35.87%/34.67%**,
but still failed the material-future and seed-wise mid-time gates. The
post-selection Cycle 3 · Cooling stage audit measured fit-joint versus future cosines of
**−0.755/−0.748** and early-outer versus future cosines of **−0.530/−0.492**.
The Parameter 1-versus-Parameter 2 future cosine was zero because the parameter blocks are
disjoint. Material separation removes direct cross-material coupling without
resolving the fit-to-third-cycle conflict. The architecture remains an
optional diagnostic extension and does not change the default model.

阶段报告形成后继续完成了后期时间权重实验。SMA-only 后期方案通过内部门禁和三种子确认，内部后期 SMA 误差降低 **8.7%**。选择后 Cycle 3 · Cooling stage 审计得到 SMA 场 RMSE **1.516 K**、HTF 场 RMSE **0.827 K**。该方案保留为专项研究检查点，公共全通道默认仍使用状态保护参考。随后对全局后期权重进行三种子复筛，后期 SMA 误差降低 **5.7%** 和 **10.2%**，但 Parameter 1 综合未来场误差对两个候选均上升，材料分层门拒绝这两种候选。针对 Parameter 1 的材料平衡权重修复筛选又出现 5.28%–6.67% 的最大状态回归，且后期 SMA 误差上升 3.4%–11.6%，因此继续保留为负面结果。

The HTF propagation diagnostic found pooled correlations of **0.968** for HTF2 state error and **0.934** for HTF4 state error with Cycle 3 · Cooling stage HTF field error. Memory correlation changes sign by material, so no causal memory claim is made.

HTF 传播诊断发现 Cycle 3 · Cooling stage HTF 场误差与 HTF2、HTF4 状态误差的合并相关系数分别为 **0.968** 和 **0.934**。记忆相关性按材料变号，因此不作记忆因果归因。

The subsequent sealed post-selection audit replays all three selected late-time checkpoints on the four historical test cases. The fixed third-cycle cohort remains at **1.516 K** SMA field RMSE and **0.827 K** HTF field RMSE. The Parameter 2 HTF case remains the limiting material condition, so the late-time profile is retained as a specialized research checkpoint and the public state-protected reference is unchanged.

随后进行的选择后封存审计使用 3 个选定后期时间检查点重放 4 个历史测试工况。固定第三循环工况的 SMA 场 RMSE 仍为 **1.516 K**，HTF 场 RMSE 为 **0.827 K**。Parameter 2 HTF 工况仍是主要限制条件，因此后期时间方案保留为专项研究检查点，公共状态保护参考不变。

The WP6 ensemble uncertainty diagnostic adds a descriptive risk signal. On the four historical test cases, spread and realized error correlate at **0.954** for state RMSE and **0.944** for future-field RMSE, while two-sigma coverage is only **22.2%** and **53.5%**. The acceptance gate remains closed until independent calibration and the physical boundaries are completed.

WP6 集成不确定性诊断补充了描述性风险信号。在 4 个历史测试工况上，离散度与实际误差的相关系数分别为状态 **0.954** 和未来场 **0.944**，但二倍标准差覆盖率只有 **22.2%** 和 **53.5%**。在独立校准和物理边界完成前，接受门继续关闭。

The 12-case HRO snapshot was also joined to the adjacent temporal12 source case index. All 12 cases carry `run_ok`, `physics_ok`, `observation_contract_ok` and `paper_grade_valid` labels, with zero invalid joins and zero new solver calls. This closes source-label validity for the archived HRO training cohort only. It does not close independent material, grid or long-horizon validation.

12 工况 HRO 快照随后与相邻 temporal12 源工况索引完成关联。12 个工况全部具有 `run_ok`、`physics_ok`、`observation_contract_ok` 和 `paper_grade_valid` 标签，关联缺失为 0、无效工况为 0，且没有新的求解器调用。这只闭合归档 HRO 训练队列的源标签有效性，不能替代独立材料、网格或长时验证。

The saved fluid-separated HRO ensemble was then rolled forward for 12 model-only cycles. All three members stayed finite and phase-bounded. Mean memory norm increased from **4.77** at cycle 1 to **6.63** at cycle 12, so the result supports numerical stability over the tested horizon while leaving long-horizon accuracy and hidden-state physical ownership open.

随后将保存的流体分离 HRO 集成模型进行 12 循环模型内推演。三个成员始终有限且相分数保持在边界内。平均记忆范数从第 1 循环的 **4.77** 增至第 12 循环的 **6.63**，因此该结果支持测试范围内的数值稳定性，但长时精度和隐藏状态的物理归属仍然开放。

## Composite late-field continuation / 复合后期场续训

After the original stage report, a protected continuation combined late HTF
supervision with terminal Parameter 2 SMA supervision. The strength-0.10 candidate
passed the registered state, entry, material and three-seed gates. Its
post-selection third-cycle SMA field RMSE decreased by **7.68%** on Cycle 3 · Heat-rejection stage and
**2.43%** on Cycle 3 · Cooling stage, while the corresponding HTF changes were **−0.11%** and
**−0.18%**. A twelve-cycle model-only rollout remained finite and reproduced
exactly after a cycle-6 restart. The candidate remains a local research
checkpoint.

原阶段报告之后，完成了受保护的复合续训，将后段 HTF 监督与末端 Parameter 2 SMA
监督结合。强度 0.10 候选通过状态、入口、材料和三种子门禁。选择后第三循环
SMA 场 RMSE 在 Cycle 3 · Heat-rejection stage、Cycle 3 · Cooling stage 分别降低 **7.68%** 和 **2.43%**，对应 HTF 变化为
**−0.11%** 和 **−0.18%**。十二循环模型内推演保持有限，并在第六循环重启后
精确复现。该候选继续作为本地研究检查点。

A terminal-memory replay corrected the cumulative-average ambiguity in the
earlier long-horizon summary. With the actual four-state first cycle and
five-state later-cycle layout, terminal cooling stage memory grows from **5.25** to
**7.75** over twelve cycles, a **47.7%** increase across the three seeds. The
terminal norm is monotone for every seed and the cycle-6 restart remains exact.
This is a model-only stability risk signal, so no default checkpoint promotion
or physical long-horizon claim follows.

终端记忆回放修正了此前长时摘要中的累计平均歧义。按照首循环 4 个状态、后续循环
5 个状态的实际布局，三种子在十二循环中 cooling stage 终端记忆范数从 **5.25** 增至
**7.75**，增长 **47.7%**。每个种子的终端范数均单调不减，第六循环重启仍逐点一致。
这只是模型内稳定性风险信号，不触发默认 checkpoint 晋级，也不能形成物理长时精度结论。

The follow-up localization places the Parameter 2 SMA gain near terminal normalized
time and intermediate radial positions. The six-branch multi-constraint screen
protected both the joint objective and the entry-field objective while adding
the late-SMA auxiliary gradient. The strength-0.10 candidate reduced the
three-seed Parameter 2 late-SMA validation error from **1.085 K** to **0.995 K**
(**8.27%**) with a maximum mandatory state-block regression of **0.088%**.
All state, entry, material and three-seed replay gates passed. A separate
protected HTF screen reduced Parameter 2 late-HTF error from **0.578 K** to **0.546 K**
(**5.52%**) with a maximum state regression of **0.275%**. The composite screen
that protects both auxiliaries selected `composite_projection_010`, and its
historical three-cycle replay remains the strongest retained continuation.
Each selected branch remains a local research checkpoint. No default model was
replaced and no physical solver was called.

后续定位显示，Parameter 2 SMA 的收益主要位于归一化末端时间和中间径向位置。六分支
多约束筛选同时保护联合目标与入口场目标，并加入后段 SMA 辅助梯度。强度 0.10
候选将三种子 Parameter 2 后段 SMA 验证误差从 **1.085 K** 降至 **0.995 K**，改善
**8.27%**，最大强制状态块回归为 **0.088%**。状态、入口、材料和三种子精确
回放门全部通过。独立的受保护 HTF 筛选将 Parameter 2 后段 HTF 误差从 **0.578 K**
降至 **0.546 K**，改善 **5.52%**，最大状态回归 **0.275%**。同时保护两个
辅助目标的复合筛选选出 `composite_projection_010`，其历史第三循环回放仍是
当前保留的最强续训方案。所有候选都只作为本地研究检查点，不替换默认模型，
也没有调用物理求解器。

The later matched HTF continuation screens tested the remaining third-cycle
HTF trade-off without opening the historical test cohort. The all-radius
mid-time candidate reduced internal mid-time HTF error by **4.67%** over all
radii and **5.93%** over the outer radius, but entry and early-outer HTF
increased by **0.20%** and **0.49%**. A boundary-balanced candidate added a
0.15-weight early-outer objective. It reduced early-outer HTF by **1.48%**,
while entry HTF increased **1.70%** and outer-mid HTF increased **0.25%**.
Both candidates failed the strict selection gates and were not promoted. Each
screen used six branches, 120 updates per branch, zero physical-solver calls
and exact six-branch replay.

随后进行的匹配 HTF 续训筛选在不打开历史测试工况的前提下检验第三循环 HTF 取舍。
全径向中段候选使内部中段 HTF 全径向误差降低 **4.67%**、外侧误差降低 **5.93%**，
但入口和早段外侧 HTF 分别上升 **0.20%** 和 **0.49%**。边界平衡候选加入权重
0.15 的早段外侧目标，使早段外侧 HTF 降低 **1.48%**，但入口 HTF 上升 **1.70%**、
中段外侧 HTF 上升 **0.25%**。两个候选均未通过严格选择门禁，也没有晋级。每个筛选
均使用六个分支、每支 120 次更新、0 次物理求解，并完成六分支精确回放。

The subsequent candidate-localization audit found that the remaining Parameter 2
mid-time trade-off is concentrated in the transition and memory path. The
Parameter 2-mid protection was almost always aligned with the protected gradients,
so it changed the low-dose continuation only at floating-point scale. A
decoder-local HTF continuation improved HTF entry by **0.69%**, early-outer HTF
by **2.19%** and future HTF by **0.31%**, while mid-time all-radius HTF
increased **0.46%** and outer-radius HTF increased **1.33%**. State, entry and
material gates remained safe, but the seed-wise mid-time gates failed. The
decoder-local branch is retained as a diagnostic checkpoint and the default
reference is unchanged. The full localization record is in
[HRO_HTF_MID_CANDIDATE_LOCALIZATION.md](HRO_HTF_MID_CANDIDATE_LOCALIZATION.md).

后续候选定位审计显示，剩余 Parameter 2 中段取舍主要集中在 transitions 和 memory 路径。
Parameter 2 中段保护几乎总是与保护梯度同向，因此低强度续训前后只有浮点尺度差异。
解码器局部 HTF 续训使 HTF 入口改善 **0.69%**、早段外侧 HTF 改善 **2.19%**、
future HTF 改善 **0.31%**，但中段 HTF 全径向误差增加 **0.46%**，外侧径向误差增加
**1.33%**。状态、入口和材料门禁保持安全，中段逐种子门禁仍失败。该分支保留为诊断
检查点，默认参考不变。完整记录见[HTF 中段候选定位](HRO_HTF_MID_CANDIDATE_LOCALIZATION.md)。

A cooling stage transition-local screen then restricted the auxiliary gradient to
`transitions.4`. HTF entry improved **0.16%** and future HTF changed by **+0.001%**,
while all-radius and outer-radius mid-time HTF changed by **+0.05%** and
**+0.18%**. The largest mean state change was **0.09%**, yet seed-wise entry
and material-field gates failed. This prefix is retained as a negative
diagnostic under the fixed budget.

随后把辅助梯度限制到 `transitions.4`。HTF 入口改善 **0.16%**，future HTF 变化
**+0.001%**，中段 HTF 全径向和外侧径向误差分别变化 **+0.05%** 和 **+0.18%**。
最大平均状态变化为 **0.09%**，但逐种子入口和材料场门禁仍失败。该前缀在固定预算下
作为负面诊断保留。

## WP2–WP4 replay recovery / WP2–WP4 回放恢复

The current scalar, state-space and operator contracts were recovered from
the adjacent archived 63-case dataset. One existing-data training run used a
37/13/13 train, calibration and test split, produced exact checkpoint
round-trips for WP2, WP3 and WP4, and passed the independent learning-integrity
audit. The run made zero physical-solver calls. All 13 test cases are Parameter 1, so
the result is a reliable local replay baseline rather than an unseen-material
or paper-grade generalization claim.

当前标量代理、状态空间和神经算子契约已从相邻归档的 63 工况数据集恢复。
一次既有数据训练使用 37/13/13 的训练、校准和测试划分，WP2、WP3、WP4 的
checkpoint 回放均逐点一致，并通过独立学习完整性审计。该过程调用物理求解器
为 0。13 个测试工况全部为 Parameter 1，因此该结果是可靠的本地回放基线，不能解释
为未见材料泛化或论文级结论。

The current project readiness matrix contains **95** reconciled evidence records
and **9** open scientific or release boundaries. The latest Cycle 3 · Cooling stage memory-reset
audit found increasing late-HTF sensitivity as memory was removed closer to
cooling stage; exact persistent replay passed on three seeds and two historical cases.
The energy contract, unseen material and grid coverage, independent long-horizon
truth, and public-release review remain open.

当前项目就绪矩阵包含 **95** 条已核对证据，仍有 **9** 项科学或发布边界开放。最新
Cycle 3 · Cooling stage 记忆清零审计发现，越接近 cooling stage 清除记忆，后段 HTF 对记忆越敏感；三个种子、
两个历史工况上的持续记忆回放均精确通过。能量契约、未见材料与网格覆盖、独立长时
真值和公开发布审查仍未闭合。

## Parameter-labeled cooling stage SMA adapter / 参数命名的冷却阶段 SMA 适配器

The next low-cost continuation replaced internal material labels in the
report-facing layer with **Parameter 1** and **Parameter 2**.  A zero-
initialized cooling stage SMA expert readout was then trained only for Parameter 1;
the shared state transition, memory, HTF readout, heat-rejection stage readout and
Parameter 2 readout were frozen.  A late-target plus early/mid source-distillation
loss was screened with two scales, three seeds and 120 updates per branch.

下一轮低成本续训将报告层的内部材料标签统一改为 **Parameter 1**、**Parameter 2**。
随后仅训练 Parameter 1 的零初始化冷却阶段 SMA 专家读出头，冻结共享状态转移、记忆、
HTF 读出、放热阶段读出和 Parameter 2 读出。使用“后段目标 + 早中段源模型蒸馏锚点”
损失，测试两个尺度、三个种子、每支 120 次更新。

The scale-0.10 candidate passed all registered internal gates.  Parameter 1
late cooling stage SMA RMSE decreased from **0.5325 K** to **0.4238 K** (**20.4%**),
while Parameter 2, both HTF channels, entry fields and all state blocks were
unchanged to replay precision.  Six checkpoints were replayed exactly and no
physical solver was called.  The selected branch is registered as a local
research candidate, not as a replacement for the default checkpoint, because
independent material/grid, energy closure and long-horizon truth remain open.

强度 0.10 候选通过全部已登记的内部门禁。Parameter 1 冷却阶段 SMA 后段 RMSE 从
**0.5325 K** 降至 **0.4238 K**（**20.4%**），Parameter 2、两个 HTF 通道、入口场和
所有状态块均保持到回放精度不变。六个检查点全部精确回放，物理求解器调用为 0。
该分支登记为本地研究候选，不替换默认检查点，因为独立材料/网格、能量闭合和长时真值
仍未完成。完整协议与结果见
[HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)。

## Third-cycle continuation comparison / 第三循环续接对照

The sealed historical replay now separates the ordinary continuation from the selected composite checkpoint by parameter group, stage, normalized time and radius. Across the four third-cycle field rows and both channels, the arithmetic mean of the non-entry time-radius RMSE windows changes from **1.0907 K** to **1.0688 K** (**−2.01%**). The Parameter 2 mean change is **−3.35%**, while the Parameter 1 mean change is only **−0.06%** because local regressions offset local gains. The largest localized regression is Parameter 1 Cycle 3 · Cooling stage SMA at late time and middle radius (**+12.27%**); the largest improvement is Parameter 2 Cycle 3 · Heat-rejection stage SMA at late time and center radius (**−14.14%**). This confirms a targeted late-SMA benefit with a remaining Parameter 1 trade-off, so the composite checkpoint remains a research continuation and the protected-state reference remains the default.

第三循环封存历史回放现已按参数组、阶段、归一化时间和径向位置，将普通续接与复合检查点分开比较。四个第三循环场记录、两个通道合并后，非入口时间—径向窗口 RMSE 的算术均值从 **1.0907 K** 变为 **1.0688 K**（**−2.01%**）。Parameter 2 平均变化为 **−3.35%**，Parameter 1 平均变化仅为 **−0.06%**，因为局部收益与局部退步相互抵消。最大局部退步是 Parameter 1 的 Cycle 3 · Cooling stage SMA 后段中间径向区域（**+12.27%**）；最大改善是 Parameter 2 的 Cycle 3 · Heat-rejection stage SMA 后段中心径向区域（**−14.14%**）。该结果确认了有针对性的 SMA 后段收益，同时保留 Parameter 1 取舍，因此复合检查点继续作为研究续接方案，状态保护参考继续作为默认方案。

The machine-readable evidence and exact replay command are recorded in [HRO_THIRD_CYCLE_CONTINUATION_COMPARISON_20261203.md](HRO_THIRD_CYCLE_CONTINUATION_COMPARISON_20261203.md) and [hro_third_cycle_continuation_20261203_r2/summary.json](../evidence/local_studies/hro_third_cycle_continuation_20261203_r2/summary.json). No new training or physical-solver call was made.

机器可读证据和精确回放命令见[HRO_THIRD_CYCLE_CONTINUATION_COMPARISON_20261203.md](HRO_THIRD_CYCLE_CONTINUATION_COMPARISON_20261203.md)及[hro_third_cycle_continuation_20261203_r2/summary.json](../evidence/local_studies/hro_third_cycle_continuation_20261203_r2/summary.json)。本轮没有新增训练或物理求解器调用。

## Protected Parameter 1 late-SMA screen / 受保护的 Parameter 1 后段 SMA 筛选

The resumed low-cost screen tested a Parameter 1 Cycle 2 · Cooling stage late-SMA auxiliary
objective at strengths **0.02** and **0.05**, with three seeds and 120
continuation updates per branch. The late-SMA proxy decreased by **6.72%** and
**11.66%**, respectively. Both candidates nevertheless failed the registered
per-seed entry, material-future and Parameter 2 late-SMA protection gates. The
stronger branch increased the Parameter 2 late-SMA proxy by **0.97%** and HTF
future error by **0.17%**. Nine checkpoints replayed exactly, no sealed test
case was opened and the physical solver was called **0** times. The branches
are retained as negative controls; the state-protected reference remains the
default checkpoint.

本次恢复的低成本筛选测试了 Parameter 1 Cycle 2 · Cooling stage 后段 SMA 辅助目标，强度为 **0.02** 和
**0.05**，三个种子、每支 120 次续接更新。后段 SMA 代理分别下降 **6.72%** 和
**11.66%**。但两个候选均未通过登记的逐种子入口门、材料后续场门和 Parameter 2
后段 SMA 保护门。更强分支使 Parameter 2 后段 SMA 代理增加 **0.97%**，HTF 后续场
误差增加 **0.17%**。9 个检查点全部精确重放，未打开封存测试工况，物理求解器调用为
**0**。两个分支作为负面对照保留，状态保护参考继续是默认检查点。

See the [bilingual screen report](HRO_PARAMETER1_COOLING_STAGE_SMA_PROTECTED_SCREEN_20261203.md)
and [machine-readable summary](../evidence/local_studies/hro_parameter1_stage4_sma_protected_20261203_r1/summary.json).

详见[双语筛选报告](HRO_PARAMETER1_COOLING_STAGE_SMA_PROTECTED_SCREEN_20261203.md)和[机器可读摘要](../evidence/local_studies/hro_parameter1_stage4_sma_protected_20261203_r1/summary.json)。

## Current-source Cycle 3 · Cooling stage transition-memory audit / 当前源代码 Cycle 3 · Cooling stage 转移—记忆审计

The earlier Cycle 3 · Cooling stage memory replay stopped because its protocol was bound to an
older `hierarchical_operator.py` hash. The repair reused the same three saved
checkpoints, two archived three-cycle cases and six memory-reset modes; it did
not retrain or call the physical solver. The current-source r5 verify-only run
replayed **3 checkpoints**, **36 controlled rollouts** and **3 gradient rows**.
Persistent replay was exact: the maximum state and field differences were both
**0**. The complete protocol, results, audit and verification record are in
[the r5 evidence bundle](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261203_r5/verification.json).

早先的 Cycle 3 · Cooling stage 记忆回放因协议绑定了旧版
`hierarchical_operator.py` 哈希而停止。修复时复用原有的三个检查点、两个归档三循环工况和六种记忆清零模式，
没有重新训练，也没有调用物理求解器。当前源代码的 r5 只读核验重放了 **3 个检查点**、**36 次受控回放**和
**3 行梯度记录**。持续记忆回放完全一致：状态和场的最大差值均为 **0**。完整协议、结果、审计和核验记录见
[r5 证据包](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261203_r5/verification.json)。

Across the three seeds, the early-outer HTF objective was strongly opposed to
the future objective in the memory path (mean gradient cosine **−0.97** for
memory projection and **−0.78** for memory FiLM), while the mid and late HTF
objectives were aligned with future error (memory-projection cosines **+0.99**
and **+0.98**). Moving the reset closer to the cooling stage readout increased the
HTF future error for both report-facing parameter groups: a cooling stage reset
raised it by **22.6%** for Parameter 1 and **28.7%** for Parameter 2, and late
HTF error by **39.9%** and **57.9%**, respectively. The SMA future metric
improved under these artificial resets, so the result identifies a memory
trade-off rather than a causal repair. The protected-state reference remains
the default, and the reset results remain diagnostic evidence.

在三个种子上，早段外侧 HTF 目标与 future 目标在记忆路径上明显相反（memory projection 平均梯度余弦为
**−0.97**，memory FiLM 为 **−0.78**），而中段和后段 HTF 目标与 future 误差同向（memory projection 余弦分别为
**+0.99** 和 **+0.98**）。将清零位置移近冷却阶段读出后，两个对外参数组的 HTF future 误差都增加：冷却阶段清零使
Parameter 1、Parameter 2 分别增加 **22.6%**、**28.7%**，后段 HTF 误差分别增加 **39.9%**、**57.9%**。
人工清零同时降低了 SMA future 指标，因此该结果揭示的是记忆取舍，而不是因果修复。状态保护参考继续作为默认方案，
清零结果只保留为诊断证据。

This closes the source-hash verification gap for the third-cycle propagation
audit. It does not close independent material or grid transfer, the physical
energy contract, or long-horizon physical accuracy. The separate 12-cycle
ensemble and terminal-memory checks remain numerical-stability evidence only:
all three members stayed finite and phase-bounded, the cycle-6 restart was
exact, and mean terminal cooling stage memory grew from **5.25** to **7.75**.

这一步闭合了第三循环传播审计的源代码哈希核验缺口，但没有闭合独立材料/网格迁移、物理能量契约或长时物理精度。
独立的 12 循环集成与终端记忆检查仍只属于数值稳定性证据：三个成员始终有限且相分数有界，第六循环重启精确一致，
冷却阶段终端记忆均值从 **5.25** 增至 **7.75**。

## Longer-horizon physical-data boundary / 更长循环物理数据边界

A read-only inventory of the authoritative historical snapshot confirms that
the physical cohort contains **10 two-cycle cases and 2 three-cycle cases**;
there are **0 physical labels beyond cycle 3**. The saved six-cycle and
twelve-cycle records are model-only rollouts with finite states, bounded phase
and exact restart checks. They are useful numerical-stability diagnostics, but
they cannot provide a physical-accuracy gate for cycles 4–12. The boundary
audit made **0** training calls and **0** physical-solver calls and is recorded
in [the hash-linked input audit](../evidence/local_studies/hro_long_horizon_input_audit_20261203_r1/verification.json).

对权威历史快照进行只读盘点确认，现有物理队列包含 **10 个两循环工况和 2 个三循环工况**，
**没有任何第三循环之后的物理标签**。已保存的六循环和十二循环记录都是模型内推演，虽然状态有限、相分数有界且重启核验精确，
但只能作为数值稳定性诊断，不能为第 4–12 循环提供物理精度门禁。本次边界审计新增训练调用 **0** 次、物理求解器调用 **0** 次，
哈希绑定证据见[更长循环输入审计](../evidence/local_studies/hro_long_horizon_input_audit_20261203_r1/verification.json)。

The longer-horizon physical-accuracy task is therefore `BLOCKED_INPUT` in the
task flow. The next permitted step is a new physical-export or simulation-data
decision with an explicit budget; model-only rollouts may continue as stability
diagnostics but must not be relabeled as longer-horizon validation.

因此，更长循环物理精度任务在任务流中标记为 `BLOCKED_INPUT`。下一步必须先取得新的物理导出或仿真数据决定，并明确预算；
模型内推演可以继续作为稳定性诊断，但不能改写为更长循环验证。
