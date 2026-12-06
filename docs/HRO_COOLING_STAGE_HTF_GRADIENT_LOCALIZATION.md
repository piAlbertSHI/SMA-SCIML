# Cycle 3 · Cooling stage HTF gradient and parameter localization

This checkpoint-only audit examines the historical three-cycle `Cycle 3 · Cooling stage` HTF
future and entry objectives at nine saved HRO checkpoints. The three groups are
the `composite_projection_010` source, its matched ordinary continuation, and
the matched early-outer HTF continuation. The audit uses autograd for local
gradient measurements and compares parameter movement against the composite
source.

The archived cases represent **Material Parameter Set 1** and **Material
Parameter Set 2**; the report and figures use the short labels Parameter 1 and
Parameter 2.

The historical Cycle 3 · Cooling stage cohort contains one Parameter 1 and one Parameter 2 case. The audit
opens that cohort for diagnosis after the matched internal screen. It does not
recompute selection, train a checkpoint, or call a physical solver. The
checkpoint and data hashes, objective definitions, and replay checks are in
the [archived localization evidence](../evidence/local_studies/hro_c3s4_htf_gradient_localization_20261128_r1/audit.json).

## Historical error windows

The values below are RMSE after the model's HTF field normalization. They are
diagnostic values across the two fixed Cycle 3 · Cooling stage cases. The matched control provides
the correct continuation reference for the early-outer branch.

| Checkpoint group | HTF future | HTF entry | Early outer | Mid all-radius | Late all-radius |
|---|---:|---:|---:|---:|---:|
| Composite source | 0.2553 | 0.2569 | 0.5088 | 0.2050 | 0.2114 |
| Matched continuation control | 0.2422 | 0.2540 | 0.4632 | 0.2030 | 0.1983 |
| Matched early-outer HTF | 0.2615 | 0.2658 | 0.3923 | 0.2529 | 0.2187 |

Relative to the matched control, the early-outer branch reduces the historical
early-outer window by **15.31%**, while increasing full future RMSE by **7.98%**,
entry RMSE by **4.61%**, and mid-window RMSE by **24.57%**. This reproduces the
internal trade-off at the objective level and explains why the branch failed
the continuation gate.

## Gradient alignment

Cosines are measured at each saved checkpoint and then averaged over the three
seeds. Positive values indicate locally aligned descent directions. Negative
values indicate a local trade-off between the two objectives.

| Relation | Composite source | Matched control | Early-outer branch |
|---|---:|---:|---:|
| Fit joint vs Cycle 3 · Cooling stage future | 0.073 | 0.103 | 0.163 |
| Fit joint vs Cycle 3 · Cooling stage entry | 0.427 | 0.388 | 0.483 |
| Cycle 3 · Cooling stage entry vs future | 0.110 | 0.125 | 0.169 |
| Cycle 3 · Cooling stage early outer vs future | **−0.728** | **−0.735** | **−0.199** |
| Cycle 3 · Cooling stage mid vs future | **0.929** | **0.925** | **0.921** |
| Cycle 3 · Cooling stage Parameter 1 future vs Parameter 2 future | 0.787 | 0.798 | 0.798 |

The early-outer objective is locally opposed to the complete future objective
at the source and control checkpoints for all three seeds. The mid-time HTF
objective is strongly aligned with the complete future objective. The branch
changes the alignment of the early-outer objective for one seed, but two seeds
remain negative and the historical mid-window error still rises.

## Parameter localization

Relative parameter movement from the composite source is concentrated in the
`transitions` module, followed by `memory_projection`, `decoder`, and
`recurrence`. The early-outer branch increases the mean relative movement in
these modules to approximately 0.0277, 0.0174, 0.0111, and 0.0100,
respectively. The matched control reaches approximately 0.0226, 0.0130,
0.0096, and 0.0085. This localizes the trade-off to the transition, memory,
and field-decoding paths rather than to the mechanical encoder alone.

## Mid-time HTF screen: completed result

The registered matched screen has now been completed and replay-audited. It
used three seeds, 120 updates per branch, the fixed six-case fit/two-case
internal-validation split, and identical sampling for the continuation control
and auxiliary branch. The physical solver was not called.

The 0.02 all-radius mid-time objective reduced pooled internal-validation
mid-window HTF RMSE from **0.2728 K to 0.2600 K** (**4.7%**), but failed the
registered per-group entry, early-outer, and future-field gates. Strength 0.05
reduced the pooled mid-window RMSE further to **0.2457 K** (**9.9%**), while
also failing the strict per-seed and per-group gates. Follow-up screens added
boundary protection, parameter-specific weighting, or decoder/transition
auxiliary objectives; none passed every protected gate. The continuation
reference therefore remains unchanged.

A separate post-selection audit of the Parameter-routed HTF readout found a
**5.85%** lower Cycle 3 · Cooling stage future HTF RMSE for Parameter 1 and a **5.86%** reduction
for Parameter 2, each on one historical condition across three seeds. The
entry and protected outputs remained invariant to numerical precision. These
two cases had already been opened for post-selection diagnostics, and the
corresponding condition-level cross-validation failed its overall gate
(Parameter 1 improved in 3/5 folds; Parameter 2 in 4/5, with one severe
regression in each group). This is descriptive evidence only; it does not
justify promotion or establish independent transfer. The detailed parameter
audit is in [HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md](HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md).

The completed run and all follow-up gates are recorded in
`evidence/local_studies/hro_htf_mid_matched_20261128_r1/` and the related
`hro_htf_mid_*_20261128_r1` / `hro_htf_mid_*_20261129_r1` study folders. No
further strength-only sweep is registered against the same two-case
validation split; another such sweep would be development tuning, not new
transfer evidence.

## Exact replay

[The HTF gradient-localization script](../examples/audit_hro_c3s4_htf_gradient_localization.py)
reproduces all nine
checkpoint analyses exactly. Verification reports nine checkpoint replays,
zero training calls, zero solver calls, no selection recomputation, and no
candidate promotion. The historical cohort is retained as a diagnostic
boundary, while internal validation remains the selection boundary.

## Material-expert extension

The later material-expert cooling stage screen was audited on the same Cycle 3 · Cooling stage cohort
with only the two disjoint expert heads left trainable. Across three seeds,
fit-joint versus Cycle 3 · Cooling stage-future cosines were **−0.755** and **−0.748** for scales
0.10 and 0.20. Early-outer versus future cosines were **−0.530** and **−0.492**.
The entry objective remained a null gradient because the time-zero frame is
fixed by the decoder gate. Parameter 1 versus Parameter 2 future cosine was zero because
their expert parameter blocks do not overlap. The expert screen therefore
removes direct cross-material coupling but leaves the fit-to-third-cycle
conflict unresolved. The exact replay is recorded in
the [archived expert-adapter evidence](../evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/results.json).

## Transition and persistent-memory sensitivity

A follow-up audit decomposed the Cycle 3 · Cooling stage HTF objectives over the recurrence,
memory projection, memory FiLM, and each of the five transition heads. It then
replayed the same three checkpoints and two historical three-cycle cases while
zeroing the incoming memory at selected cycle-3 transitions. All 36 controlled
rollouts were recomputed in verification, and the persistent path matched the
standard model forward exactly. No checkpoint was trained or changed.

The early-outer HTF objective opposed the complete future objective for every
seed in every inspected parameter group. Mean cosine values were **−0.969** for
`memory_projection`, **−0.777** for `memory_film`, **−0.753** for `recurrence`,
and **−0.919** for the restart transition `transitions.5`. The mid-time and
late-time objectives were aligned with future HTF error across all seeds; their
mean cosines in `memory_projection` were **0.994** and **0.984**. This places the
early-outer trade-off in the recurrent state path as well as the decoder.

| Memory zeroed before | Parameter 1 future HTF change | Parameter 2 future HTF change | Parameter 1 late HTF change | Parameter 2 late HTF change |
|---|---:|---:|---:|---:|
| Cycle 3, stage 5 restart | +3.48% | +1.56% | +5.11% | +3.87% |
| Cycle 3, stage 1 | +6.99% | +3.73% | +10.57% | +9.01% |
| Cycle 3, heat-rejection stage | +13.21% | +8.04% | +20.27% | +18.42% |
| Cycle 3, stage 3 | +17.39% | +14.71% | +27.86% | +31.61% |
| Cycle 3, cooling stage | +22.58% | +28.73% | +39.90% | +57.91% |

Changes are relative RMSE differences from persistent-memory replay, averaged
over three seeds for each material's single historical case. Clearing memory at
cooling stage leaves the entry frame unchanged because the decoder enforces its
initial field, while Parameter 2 late HTF error rises by **57.91%**. The increasing
stage-wise sensitivity shows that later transition context materially affects
the decoded field. It does not prove the same response on new designs or unseen
materials, and resetting memory is an inference ablation rather than a
physically valid restart policy.

The authoritative protocol, checkpoint hashes, per-seed gradient groups,
per-material reset scores, exact-replay checks, and verification record are in
the [persistent-memory audit evidence](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261130_r4/results.json).
Earlier audit iterations are retained as provenance; only the verified r4
record is bound into the current readiness matrix.

---

# Cycle 3 · Cooling stage HTF 梯度与参数定位

本审计在九个已保存 HRO 检查点上分析历史三循环 `Cycle 3 · Cooling stage` 的 HTF future 与入口
目标。三个检查点组分别为 `composite_projection_010` 来源、匹配的普通续训和匹配
的早段外侧 HTF 续训。审计只用 autograd 测量局部梯度，并把参数变化相对于复合
来源检查点进行定位。

归档工况对应 **Material Parameter Set 1** 和 **Material Parameter Set 2**；报告和图表中
分别简写为 Parameter 1 与 Parameter 2。

历史 `Cycle 3 · Cooling stage` 队列包含一个 Parameter 1 工况和一个 Parameter 2 工况。匹配内部筛选完成后，本审计
打开该队列用于诊断，不重新计算筛选、不训练检查点、不调用物理求解器。检查点、数据
哈希、目标定义和回放证据位于
[归档定位证据](../evidence/local_studies/hro_c3s4_htf_gradient_localization_20261128_r1/audit.json)。

## 历史误差窗口

下表为经过模型 HTF 场归一化后的 RMSE，覆盖两个固定 `Cycle 3 · Cooling stage` 工况。匹配普通续训
作为早段外侧分支的正确续训对照。

| 检查点组 | HTF future | HTF 入口 | 早段外侧 | 中段全半径 | 后段全半径 |
|---|---:|---:|---:|---:|---:|
| 复合来源 | 0.2553 | 0.2569 | 0.5088 | 0.2050 | 0.2114 |
| 匹配普通续训 | 0.2422 | 0.2540 | 0.4632 | 0.2030 | 0.1983 |
| 匹配早段外侧 HTF | 0.2615 | 0.2658 | 0.3923 | 0.2529 | 0.2187 |

相对于匹配普通续训，早段外侧分支使历史早段外侧窗口下降 **15.31%**，同时使
完整 future RMSE 上升 **7.98%**、入口 RMSE 上升 **4.61%**、中段 RMSE 上升
**24.57%**。这在目标层面复现了内部筛选的取舍，也解释了分支未通过续训门禁的原因。

## 梯度对齐

余弦值在每个保存检查点上计算，再对三个种子取均值。正值表示局部下降方向一致，
负值表示两个目标在局部存在取舍。

| 关系 | 复合来源 | 匹配普通续训 | 早段外侧分支 |
|---|---:|---:|---:|
| 拟合联合目标 vs Cycle 3 · Cooling stage future | 0.073 | 0.103 | 0.163 |
| 拟合联合目标 vs Cycle 3 · Cooling stage 入口 | 0.427 | 0.388 | 0.483 |
| Cycle 3 · Cooling stage 入口 vs future | 0.110 | 0.125 | 0.169 |
| Cycle 3 · Cooling stage 早段外侧 vs future | **−0.728** | **−0.735** | **−0.199** |
| Cycle 3 · Cooling stage 中段 vs future | **0.929** | **0.925** | **0.921** |
| Cycle 3 · Cooling stage Parameter 1 future vs Parameter 2 future | 0.787 | 0.798 | 0.798 |

在来源和普通续训检查点上，早段外侧目标与完整 future 目标对三个种子均呈局部反向。
中段 HTF 目标与完整 future 目标高度一致。早段外侧分支使一个种子的局部对齐改变，
但另外两个种子仍为负，历史中段误差仍然上升。

## 参数定位

相对于复合来源的参数变化主要集中在 `transitions`，随后是
`memory_projection`、`decoder` 和 `recurrence`。早段外侧分支的平均相对变化约为
0.0277、0.0174、0.0111 和 0.0100。匹配普通续训约为 0.0226、0.0130、0.0096
和 0.0085。取舍集中在状态转移、记忆和场解码路径，而不是机械编码器单一路径。

## 中段 HTF 筛选：已完成结果

登记的匹配筛选已完成并通过回放审计。实验使用三个随机种子、每分支 120 次更新、固定的
6 个拟合工况和 2 个内部验证工况；普通续训对照与辅助目标分支使用相同的逐步采样序列，
没有调用物理求解器。

强度 0.02 的全半径中段目标使内部验证的汇总 HTF RMSE 从 **0.2728 K 降至 0.2600 K**
（**4.7%**），但未通过逐参数组入口、早段外侧和 future 场门。强度 0.05 将中段 RMSE
进一步降至 **0.2457 K**（**9.9%**），但仍未通过严格的逐种子和逐参数组门。后续筛选
分别加入边界保护、参数组权重或解码器/转移辅助目标，仍无候选通过全部保护门。因此继续
使用原有续训参考模型。

另一个选择后的参数路由 HTF 审计显示，在两个历史工况上，Parameter 1 的 Cycle 3 · Cooling stage future
HTF RMSE 降低 **5.85%**，Parameter 2 降低 **5.86%**，均统计三个种子。入口和受保护
输出在数值精度内保持不变。但这两个工况此前已用于选择后的诊断；对应的按工况交叉验证
未通过总体门槛（Parameter 1 有 3/5 折改善，Parameter 2 有 4/5 折改善，且每组均有
一个严重退步折）。因此这些只能作为描述性证据，不能用于候选晋级或证明独立迁移。详细
参数审计见[参数组读出审计](HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md)。

完成的运行及后续门控记录在
`evidence/local_studies/hro_htf_mid_matched_20261128_r1/`，相关后续筛选记录在
`hro_htf_mid_*_20261128_r1` 和 `hro_htf_mid_*_20261129_r1` 目录。当前不再针对相同的
两个验证工况登记单纯改变强度的扫描；这样的扫描属于开发调参，不能产生新的迁移证据。

## 精确回放

[HTF 梯度定位脚本](../examples/audit_hro_c3s4_htf_gradient_localization.py)可以逐点复现九个检查点分析。
验证结果为九个检查点回放、0 次训练、0 次物理求解、未重算筛选且无候选晋级。历史
队列作为诊断边界保存，内部验证集仍是候选筛选边界。

## 材料专家扩展

随后在相同 Cycle 3 · Cooling stage 队列上审计材料专家冷却阶段筛选，只保留两个互不重叠的专家头可训练。
三个种子下，强度 0.10 和 0.20 的拟合联合目标与 Cycle 3 · Cooling stage future 平均余弦分别为 **−0.755** 和 **−0.748**，
早段外侧与 future 分别为 **−0.530** 和 **−0.492**。由于解码器门控固定时间零帧，入口目标仍为 null 梯度。
Parameter 1 与 Parameter 2 future 的余弦为 0，因为两组专家参数块没有重叠。材料专家筛选消除了直接跨材料耦合，
但拟合目标与第三循环目标的冲突仍未解决。精确回放记录在
[归档材料专家证据](../evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/results.json)。

## 转移与持续记忆敏感性

后续审计把 Cycle 3 · Cooling stage HTF 目标梯度分解到循环单元、记忆投影、记忆 FiLM 和五个独立转移头，
并在相同的三个检查点、两个历史三循环工况上，于 cycle 3 的指定转移前将输入记忆置零。
验证阶段重新计算全部 36 组受控回放，持续记忆路径与标准模型 forward 逐点完全一致。
没有训练或改动任何检查点。

对所有种子和检查参数组，早段外侧 HTF 目标均与完整 future 目标相反。平均余弦在
`memory_projection` 为 **−0.969**、`memory_film` 为 **−0.777**、`recurrence` 为
**−0.753**，在重启转移 `transitions.5` 为 **−0.919**。中段和后段目标则均与 future
HTF 误差对齐；`memory_projection` 上的平均余弦分别为 **0.994** 和 **0.984**。因此，
早段外侧取舍同时涉及循环状态路径和场解码路径。

| 记忆清零位置 | Parameter 1 future HTF 变化 | Parameter 2 future HTF 变化 | Parameter 1 后段 HTF 变化 | Parameter 2 后段 HTF 变化 |
|---|---:|---:|---:|---:|
| cycle 3，stage 5 重启前 | +3.48% | +1.56% | +5.11% | +3.87% |
| cycle 3，stage 1 前 | +6.99% | +3.73% | +10.57% | +9.01% |
| cycle 3，heat-rejection stage 前 | +13.21% | +8.04% | +20.27% | +18.42% |
| cycle 3，stage 3 前 | +17.39% | +14.71% | +27.86% | +31.61% |
| cycle 3，cooling stage 前 | +22.58% | +28.73% | +39.90% | +57.91% |

变化量是每种材料各自单个历史工况上的三种子平均相对 RMSE 差异，基准为持续记忆回放。
cooling stage 前清零时入口帧保持不变，因为解码器对初始场施加硬约束；但 Parameter 2 后段 HTF
误差增加 **57.91%**。逐阶段增长的敏感性说明后续转移上下文会实质影响解码场。该结果
不能证明模型在新设计或未见材料上有相同响应；清零记忆是推理消融，也不是物理有效的
重启策略。

权威协议、检查点哈希、逐种子梯度分组、逐材料清零评分、精确回放检查和验证记录位于
[持续记忆审计证据](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261130_r4/results.json)。更早的审计轮次作为
过程记录保留；当前 readiness 矩阵只绑定通过验证的 r4 记录。
