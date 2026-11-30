# c3s4 HTF gradient and parameter localization

This checkpoint-only audit examines the historical three-cycle `c3s4` HTF
future and entry objectives at nine saved HRO checkpoints. The three groups are
the `composite_projection_010` source, its matched ordinary continuation, and
the matched early-outer HTF continuation. The audit uses autograd for local
gradient measurements and compares parameter movement against the composite
source.

The historical c3s4 cohort contains one Parameter 1 and one Parameter 2 case. The audit
opens that cohort for diagnosis after the matched internal screen. It does not
recompute selection, train a checkpoint, or call a physical solver. The
checkpoint and data hashes, objective definitions, and replay checks are in
`evidence/local_studies/hro_c3s4_htf_gradient_localization_20261128_r1/`.

## Historical error windows

The values below are RMSE after the model's HTF field normalization. They are
diagnostic values across the two fixed c3s4 cases. The matched control provides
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
| Fit joint vs c3s4 future | 0.073 | 0.103 | 0.163 |
| Fit joint vs c3s4 entry | 0.427 | 0.388 | 0.483 |
| c3s4 entry vs future | 0.110 | 0.125 | 0.169 |
| c3s4 early outer vs future | **−0.728** | **−0.735** | **−0.199** |
| c3s4 mid vs future | **0.929** | **0.925** | **0.921** |
| c3s4 Parameter 1 future vs Parameter 2 future | 0.787 | 0.798 | 0.798 |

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

## Decision and next protocol

The audit supports a mid-time HTF continuation objective as the next low-cost
candidate family. A future matched screen should use the same source,
optimizer state, RNG state, three seeds, and per-step sampling sequence. It
should protect the joint and entry objectives, target the `c2s4` HTF window
from normalized time `0.20` to `0.60` over all radii, and keep the existing
per-material entry, mid-time, state, and future-field gates. Suggested
strengths are 0.02 and 0.05. This recommendation is a protocol proposal only.

The draft protocol is
`evidence/local_studies/hro_htf_mid_matched_protocol_20261128_r1/next_stage_protocol.json`.
It specifies one 0.02 candidate plus its matched control across three seeds and
120 updates per branch. The estimated CPU budget is 20–25 minutes with six
new training branches, zero physical simulations, and no historical test
opening. Launch requires explicit approval.

The prepared runner is
`examples/hro_htf_mid_matched_screen.py`. Its source preflight passed with the
registered three checkpoints, three optimizer states, data hashes, six/two
case split, zero solver calls, and no historical-test access. The experiment
output directory remains absent until launch approval.

## Exact replay

`examples/audit_hro_c3s4_htf_gradient_localization.py` reproduces all nine
checkpoint analyses exactly. Verification reports nine checkpoint replays,
zero training calls, zero solver calls, no selection recomputation, and no
candidate promotion. The historical cohort is retained as a diagnostic
boundary, while internal validation remains the selection boundary.

## Material-expert extension

The later material-expert stage-4 screen was audited on the same c3s4 cohort
with only the two disjoint expert heads left trainable. Across three seeds,
fit-joint versus c3s4-future cosines were **−0.755** and **−0.748** for scales
0.10 and 0.20. Early-outer versus future cosines were **−0.530** and **−0.492**.
The entry objective remained a null gradient because the time-zero frame is
fixed by the decoder gate. Parameter 1 versus Parameter 2 future cosine was zero because
their expert parameter blocks do not overlap. The expert screen therefore
removes direct cross-material coupling but leaves the fit-to-third-cycle
conflict unresolved. The exact replay is recorded in
`evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/`.

## Transition and persistent-memory sensitivity

A follow-up audit decomposed the c3s4 HTF objectives over the recurrence,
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
| Cycle 3, stage 2 | +13.21% | +8.04% | +20.27% | +18.42% |
| Cycle 3, stage 3 | +17.39% | +14.71% | +27.86% | +31.61% |
| Cycle 3, stage 4 | +22.58% | +28.73% | +39.90% | +57.91% |

Changes are relative RMSE differences from persistent-memory replay, averaged
over three seeds for each material's single historical case. Clearing memory at
stage 4 leaves the entry frame unchanged because the decoder enforces its
initial field, while Parameter 2 late HTF error rises by **57.91%**. The increasing
stage-wise sensitivity shows that later transition context materially affects
the decoded field. It does not prove the same response on new designs or unseen
materials, and resetting memory is an inference ablation rather than a
physically valid restart policy.

The authoritative protocol, checkpoint hashes, per-seed gradient groups,
per-material reset scores, exact-replay checks, and verification record are in
`evidence/local_studies/hro_c3s4_transition_memory_audit_20261130_r4/`.
Earlier audit iterations are retained as provenance; only the verified r4
record is bound into the current readiness matrix.

---

# c3s4 HTF 梯度与参数定位

本审计在九个已保存 HRO 检查点上分析历史三循环 `c3s4` 的 HTF future 与入口
目标。三个检查点组分别为 `composite_projection_010` 来源、匹配的普通续训和匹配
的早段外侧 HTF 续训。审计只用 autograd 测量局部梯度，并把参数变化相对于复合
来源检查点进行定位。

历史 `c3s4` 队列包含一个 Parameter 1 工况和一个 Parameter 2 工况。匹配内部筛选完成后，本审计
打开该队列用于诊断，不重新计算筛选、不训练检查点、不调用物理求解器。检查点、数据
哈希、目标定义和回放证据位于
`evidence/local_studies/hro_c3s4_htf_gradient_localization_20261128_r1/`。

## 历史误差窗口

下表为经过模型 HTF 场归一化后的 RMSE，覆盖两个固定 `c3s4` 工况。匹配普通续训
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
| 拟合联合目标 vs c3s4 future | 0.073 | 0.103 | 0.163 |
| 拟合联合目标 vs c3s4 入口 | 0.427 | 0.388 | 0.483 |
| c3s4 入口 vs future | 0.110 | 0.125 | 0.169 |
| c3s4 早段外侧 vs future | **−0.728** | **−0.735** | **−0.199** |
| c3s4 中段 vs future | **0.929** | **0.925** | **0.921** |
| c3s4 Parameter 1 future vs Parameter 2 future | 0.787 | 0.798 | 0.798 |

在来源和普通续训检查点上，早段外侧目标与完整 future 目标对三个种子均呈局部反向。
中段 HTF 目标与完整 future 目标高度一致。早段外侧分支使一个种子的局部对齐改变，
但另外两个种子仍为负，历史中段误差仍然上升。

## 参数定位

相对于复合来源的参数变化主要集中在 `transitions`，随后是
`memory_projection`、`decoder` 和 `recurrence`。早段外侧分支的平均相对变化约为
0.0277、0.0174、0.0111 和 0.0100。匹配普通续训约为 0.0226、0.0130、0.0096
和 0.0085。取舍集中在状态转移、记忆和场解码路径，而不是机械编码器单一路径。

## 决策与下一协议

本审计支持把中段 HTF 续训目标作为下一轮低成本候选族。后续匹配筛选应复用同一来源、
优化器状态、随机状态、三个种子和逐步采样序列。目标可采用 `c2s4` 归一化时间
`0.20–0.60` 的全半径 HTF 窗口，保护联合目标和入口目标，并保留逐材料入口、
中段、状态和 future 场门禁。建议强度为 0.02 和 0.05。本建议只形成协议草案。

协议草案位于
`evidence/local_studies/hro_htf_mid_matched_protocol_20261128_r1/next_stage_protocol.json`。
当前草案只包含一个 0.02 候选及其匹配对照，三个种子、每个分支 120 次更新。预计
CPU 时间为 20–25 分钟，共 6 个新训练分支，0 次物理仿真，不打开历史测试集。启动前
需要明确批准。

待运行脚本为 `examples/hro_htf_mid_matched_screen.py`。来源预检已通过，登记的三个
检查点、三个优化器状态、数据哈希、6/2 工况切分、0 次求解器调用和历史测试隔离均已
核对。获得批准前不会创建实验输出目录。

## 精确回放

`examples/audit_hro_c3s4_htf_gradient_localization.py` 可以逐点复现九个检查点分析。
验证结果为九个检查点回放、0 次训练、0 次物理求解、未重算筛选且无候选晋级。历史
队列作为诊断边界保存，内部验证集仍是候选筛选边界。

## 材料专家扩展

随后在相同 c3s4 队列上审计材料专家阶段 4 筛选，只保留两个互不重叠的专家头可训练。
三个种子下，强度 0.10 和 0.20 的拟合联合目标与 c3s4 future 平均余弦分别为 **−0.755** 和 **−0.748**，
早段外侧与 future 分别为 **−0.530** 和 **−0.492**。由于解码器门控固定时间零帧，入口目标仍为 null 梯度。
Parameter 1 与 Parameter 2 future 的余弦为 0，因为两组专家参数块没有重叠。材料专家筛选消除了直接跨材料耦合，
但拟合目标与第三循环目标的冲突仍未解决。精确回放记录在
`evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/`。

## 转移与持续记忆敏感性

后续审计把 c3s4 HTF 目标梯度分解到循环单元、记忆投影、记忆 FiLM 和五个独立转移头，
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
| cycle 3，stage 2 前 | +13.21% | +8.04% | +20.27% | +18.42% |
| cycle 3，stage 3 前 | +17.39% | +14.71% | +27.86% | +31.61% |
| cycle 3，stage 4 前 | +22.58% | +28.73% | +39.90% | +57.91% |

变化量是每种材料各自单个历史工况上的三种子平均相对 RMSE 差异，基准为持续记忆回放。
stage 4 前清零时入口帧保持不变，因为解码器对初始场施加硬约束；但 Parameter 2 后段 HTF
误差增加 **57.91%**。逐阶段增长的敏感性说明后续转移上下文会实质影响解码场。该结果
不能证明模型在新设计或未见材料上有相同响应；清零记忆是推理消融，也不是物理有效的
重启策略。

权威协议、检查点哈希、逐种子梯度分组、逐材料清零评分、精确回放检查和验证记录位于
`evidence/local_studies/hro_c3s4_transition_memory_audit_20261130_r4/`。更早的审计轮次作为
过程记录保留；当前 readiness 矩阵只绑定通过验证的 r4 记录。
