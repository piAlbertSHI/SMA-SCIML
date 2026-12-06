# Cooling stage HTF frozen readout adapters / 冷却阶段 HTF 冻结读出适配器

**Date / 日期:** 2026-11-29
**Scope / 范围:** existing data and protected-state checkpoints only. No physical-solver calls and no candidate promotion.

## Purpose / 目的

The preceding HTF mid-time screens showed a useful local improvement but failed
the seed-wise and material-wise gates. This study isolates the cooling stage fluid
readout from the coupled state and transition dynamics. It asks whether a
bounded readout-only correction can reduce the Cycle 2 · Cooling stage mid-time HTF error without
changing state, entry, or the remaining field path.

前序 HTF 中段筛选能够改善局部指标，但没有同时通过逐种子和逐材料门禁。本研究把冷却阶段
流体读出与状态和转移动力学隔离，检查受界定的读出修正是否能降低 Cycle 2 · Cooling stage 中段 HTF 误差，
同时保持状态、入口和其余场路径不变。

## Protocol / 协议

- Six fitting cases and two internal validation cases were fixed before screening. Four historical cases remained sealed.
- Three seeds and two scales were used. Each branch ran 120 updates.
- The base state and all transition parameters were frozen. Only a zero-initialized cooling stage fluid residual head was trainable.
- The material-conditioned variant used a two-class one-hot material feature and separate cooling stage residual heads for Parameter 1 and Parameter 2.
- The shared and material-conditioned screens used the same split, optimizer budget and strict state, entry, material-future and seed-wise mid-time gates.

| Screen | Internal mid HTF change | Future HTF change | Gate result |
|---|---:|---:|---|
| Shared frozen adapter, scale 0.10 | −32.43% | +0.05% | Rejected |
| Shared frozen adapter, scale 0.20 | −33.32% | +0.03% | Rejected |
| Material-conditioned adapter, scale 0.10 | −32.67% | −0.03% | Rejected |
| Material-conditioned adapter, scale 0.20 | −33.58% | −0.02% | Rejected |

The material-conditioned adapter kept state and entry gates safe and changed
the protected state only at floating-point scale. Its material-future gate
still failed because the improvement was not non-regressive for every
material–seed pair. At scale 0.10, Parameter 1 future HTF changed by
`+0.224%`, `+0.602%`, and `−1.004%` across the three seeds, while Parameter 2 changed
by `−0.567%`, `+0.083%`, and `+0.345%`. At scale 0.20, Parameter 1 regressed in all
three seeds and Parameter 2 regressed in the third seed. The seed-wise mid-time gate
also failed, despite the aggregate reduction.

材料条件适配器保持状态和入口门禁安全，受保护状态只出现浮点尺度变化。其逐材料未来场门禁仍未通过，
因为改善没有在每个材料—种子组合上保持不退步。强度 0.10 下，三种子 Parameter 1 future HTF 变化为
`+0.224%`、`+0.602%` 和 `−1.004%`，Parameter 2 变化为 `−0.567%`、`+0.083%` 和 `+0.345%`。
强度 0.20 下，Parameter 1 三个种子均退步，Parameter 2 第三个种子退步。虽然聚合中段误差下降，逐种子中段门禁仍失败。

## Architecture / 架构

The new optional configuration flag
`decoder_material_fluid_stage_residual_head` adds two zero-initialized
material-conditioned stage heads to `CoordinateDecoder`. The default remains
disabled, so existing checkpoints and the public benchmark path retain their
original architecture. The implementation is in
[`SciML/models/v13/hierarchical_operator.py`](../SciML/models/v13/hierarchical_operator.py).
The screen scripts are
[`hro_htf_stage4_frozen_adapter_screen.py`](../examples/hro_htf_stage4_frozen_adapter_screen.py)
and
[`hro_htf_stage4_material_adapter_screen.py`](../examples/hro_htf_stage4_material_adapter_screen.py).

新增可选配置 `decoder_material_fluid_stage_residual_head`，在 `CoordinateDecoder` 中加入两个
零初始化的材料条件阶段头。默认配置保持关闭，因此既有 checkpoint 和公共基准路径的架构不变。
实现位于 [`hierarchical_operator.py`](../SciML/models/v13/hierarchical_operator.py)，筛选脚本见
[`hro_htf_stage4_frozen_adapter_screen.py`](../examples/hro_htf_stage4_frozen_adapter_screen.py)
和 [`hro_htf_stage4_material_adapter_screen.py`](../examples/hro_htf_stage4_material_adapter_screen.py)。

## Reproducibility and decision / 可复核性与决策

- Material screen: [summary.json](../evidence/local_studies/hro_htf_stage4_material_adapter_20261129_r1/summary.json), [protocol.json](../evidence/local_studies/hro_htf_stage4_material_adapter_20261129_r1/protocol.json).
- Shared adapter: [summary.json](../evidence/local_studies/hro_htf_stage4_frozen_adapter_20261129_r5/summary.json), [protocol.json](../evidence/local_studies/hro_htf_stage4_frozen_adapter_20261129_r5/protocol.json).
- The material screen completed six fresh branches, used zero physical-solver calls and passed six checkpoint replays in verify-only mode.
- The shared adapter was assembled from six completed branches after a post-run aggregation repair. Its recovery used zero fresh training calls, and its six checkpoint replays passed.
- Failed intermediate runs `r1`–`r4` are preserved. They document the tolerance, stage-slice, aggregation and recovery defects instead of being overwritten.
- No branch passed the strict gates. The protected-state reference remains the default and no historical sealed test cohort was opened.

材料条件筛选完成 6 个新分支，物理求解器调用为 0，verify-only 完成 6 个 checkpoint 回放。
共享适配器在聚合代码修复后由 6 个已完成分支组装，恢复阶段没有新的训练调用，6 个 checkpoint 回放通过。
中间失败运行 `r1`–`r4` 均被保留，分别记录容差、阶段切片、聚合和恢复缺陷，没有覆盖失败证据。
没有分支通过严格门禁，状态保护参考继续作为默认模型，也没有打开历史封存测试集。

## Material-expert cooling stage screen / 材料专家冷却阶段筛选

To test whether the material-wise conflict came from a shared correction
parameter, the optional decoder was extended with one independent zero-
initialized cooling stage residual head for each material class. The six-branch
screen used the same six fitting cases, two internal validation cases, three
seeds and 120 updates per branch. Only the two expert heads were trainable.
The scale-0.10 and scale-0.20 candidates reduced the aggregate internal
mid-time HTF proxy by **35.87%** and **34.67%**, respectively, while leaving the
state and entry metrics unchanged at numerical precision. Both candidates
failed the seed-wise mid-time and material-future gates. The Parameter 1 future HTF
change was **+0.24%** and **+0.85%**, whereas Parameter 2 changed by **−0.47%** and
**−0.71%**. No candidate was promoted.

为检验材料间冲突是否来自共享修正参数，新增了可选解码器结构，为每种材料配置一个独立的、零初始化的冷却阶段残差头。
六分支筛选沿用 6 个拟合工况、2 个内部验证工况、3 个种子和每支 120 次更新，仅训练两个材料专家头。
强度 0.10 和 0.20 使内部中段 HTF 代理聚合误差分别降低 **35.87%** 和 **34.67%**，状态和入口指标只发生数值精度范围内的变化。
两个候选仍未通过逐种子中段和逐材料 future 门禁。Parameter 1 future HTF 分别变化 **+0.24%** 和 **+0.85%**，Parameter 2 分别变化
**−0.47%** 和 **−0.71%**。没有候选晋级。

The post-selection Cycle 3 · Cooling stage autograd audit kept only the expert heads trainable.
The fit-joint versus Cycle 3 · Cooling stage-future cosine was **−0.755** at scale 0.10 and
**−0.748** at scale 0.20. The Cycle 3 · Cooling stage early-outer versus future cosine was
**−0.530** and **−0.492** across the three seeds. The entry objective had a
null gradient because the time-zero frame is fixed by the decoder gate. The
Parameter 1-versus-Parameter 2 future cosine was exactly zero because the two material
experts are disjoint parameter blocks. This removes direct cross-material
gradient coupling, but it does not align the fitting objective with the
third-cycle future objective. The result supports a transition-aware or
representation-level follow-up instead of another shared readout weight.

筛选后 Cycle 3 · Cooling stage 自动微分审计只保留材料专家头可训练。拟合联合目标与 Cycle 3 · Cooling stage future 的平均余弦在强度 0.10 和 0.20 下分别为
**−0.755** 和 **−0.748**，Cycle 3 · Cooling stage 早段外侧与 future 的平均余弦分别为 **−0.530** 和 **−0.492**。
由于解码器门控固定了时间零帧，入口目标在该参数子空间上仍为 null 梯度。由于两个材料专家占据互不重叠的参数块，Parameter 1 与 Parameter 2
future 梯度余弦为 0。这消除了直接的跨材料梯度耦合，却没有使拟合目标与第三循环 future 目标对齐，后续应转向转移感知或表示级方案，
而不是继续增加共享读出权重。

Evidence: [material-expert screen summary](../evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1/summary.json), [material-expert protocol](../evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1/protocol.json), and [Cycle 3 · Cooling stage expert-gradient audit](../evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/results.json).

证据见[材料专家筛选汇总](../evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1/summary.json)、[材料专家协议](../evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1/protocol.json)和[Cycle 3 · Cooling stage 材料专家梯度审计](../evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/results.json)。

## Gradient alignment and future protection / 梯度对齐与 future 保护

The corrected checkpoint-only audit freezes every parameter except the actual
cooling stage material-conditioned decoder head before measuring gradients. It
measured the following mean cosine values across three seeds.

| Adapter | Joint vs Parameter 2 mid | Entry vs Parameter 2 mid | Future vs Parameter 2 mid | Parameter 1 mid vs Parameter 2 mid |
|---|---:|---:|---:|---:|
| Scale 0.10 | +0.428 | null | +0.387 | −0.455 |
| Scale 0.20 | +0.516 | null | +0.472 | −0.183 |

The entry objective has a null gradient in this head because the decoder gate
fixes the reported time-zero frame. Future HTF is moderately aligned with the
Parameter 2 mid-time objective, while Parameter 1 and Parameter 2 mid-time directions remain
opposed. A follow-up added a material-balanced future term to the adapter loss.
Its internal mid-time error fell by **34.40%** and **34.27%** at future weights
0.50 and 1.00, while the aggregate future HTF changed by **−0.05%** and
**+0.02%**. Both branches still failed the material-future and seed-wise
mid-time gates.

校正后的 checkpoint-only 审计在计算梯度前冻结除冷却阶段材料条件解码头之外的所有参数，三种子平均余弦见上表。
由于解码器门控固定了报告的时间零帧，入口目标在该参数子空间上是 null 梯度。future HTF 与 Parameter 2 中段目标中等同向，
Parameter 1 与 Parameter 2 中段方向仍相反。随后在适配器损失中加入材料平衡 future 项，future 权重 0.50 和 1.00 下内部中段误差
分别降低 **34.40%** 和 **34.27%**，聚合 future HTF 分别变化 **−0.05%** 和 **+0.02%**。两个分支仍未通过逐材料
future 和逐种子中段门禁。

The first gradient report in `r2` included gradients from the frozen operator
because checkpoint loading reset `requires_grad` on all parameters. Runs `r3`
and `r4` preserve the two repair failures. The corrected replay is recorded in
`r5` and is the only gradient result used for the decision below.

第一次梯度报告 `r2` 因 checkpoint 加载后所有参数重新变为可求导，混入了冻结算子路径的梯度。`r3` 和 `r4` 保留了两次修复失败，
校正后的回放记录在 `r5`，下面的决策只使用 `r5` 结果。

The first future-protection launch exited before training because the wrapper
referenced a source-path constant from the wrong module. The failed directory
`hro_htf_stage4_material_future_protected_20261129_r1` is preserved. After
repair, `r2` completed six fresh branches and passed six checkpoint replays.

第一次 future 保护启动在训练前因包装脚本引用错误模块的来源路径常量而退出，失败目录
`hro_htf_stage4_material_future_protected_20261129_r1` 已保留。修复后 `r2` 完成 6 个新分支并通过 6 个 checkpoint 回放。

Evidence: [corrected gradient alignment results](../evidence/local_studies/hro_htf_stage4_adapter_gradient_alignment_20261129_r5/results.json), [future-protected screen summary](../evidence/local_studies/hro_htf_stage4_material_future_protected_20261129_r2/summary.json), and [future-protected protocol](../evidence/local_studies/hro_htf_stage4_material_future_protected_20261129_r2/protocol.json).

证据见[校正后的梯度对齐结果](../evidence/local_studies/hro_htf_stage4_adapter_gradient_alignment_20261129_r5/results.json)、[future 保护筛选汇总](../evidence/local_studies/hro_htf_stage4_material_future_protected_20261129_r2/summary.json)和[future 保护协议](../evidence/local_studies/hro_htf_stage4_material_future_protected_20261129_r2/protocol.json)。

The result supports the next diagnostic direction: the remaining trade-off is
not solved by a frozen cooling stage readout alone. Further work should use a
representation-level or transition-aware design and retain the same
material-wise, seed-wise and future-field gates. Independent material, grid,
long-horizon truth and the energy contract remain open.

该结果表明，仅冻结状态后增加冷却阶段读出头不能解决剩余取舍。后续若继续，应采用表示级或转移感知方案，
并保留相同的逐材料、逐种子和 future 场门禁。独立材料、独立网格、长时真值和能量契约仍未闭合。
