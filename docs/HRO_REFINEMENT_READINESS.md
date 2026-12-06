# HRO refinement readiness

The current HRO refinement archive reconciles three protected continuation screens and their independent historical three-cycle replays. The strongest local candidate is `composite_projection_010`, which combines late HTF supervision with terminal Parameter 2 SMA supervision and protects the joint and entry-field objectives.

The composite candidate passes the registered internal gates across three seeds. Its frozen historical three-cycle replay reduces SMA field error by **7.68%** on Cycle 3 · Heat-rejection stage and **2.43%** on Cycle 3 · Cooling stage, while preserving HTF field error. Exact replay checks return zero maximum difference for all six post-selection checkpoints. The candidate remains a local checkpoint and has not replaced the default model.

The same checkpoint remains finite through 12 model-only cycles and reproduces the direct rollout exactly after a cycle-6 restart. A terminal cooling stage memory replay, using the actual four-state first-cycle and five-state later-cycle layout, reports a mean norm increase from **5.25** to **7.75** (**47.7%**, three seeds). This is execution-stability evidence and does not provide twelve-cycle physical accuracy.

A post-selection time-and-radius audit localizes the third-cycle SMA gain to the
Parameter 2 terminal window. The mean improvements are 0.3345 K at normalized time
1.00 for Cycle 3 · Heat-rejection stage and 0.3049 K at 0.98 for Cycle 3 · Cooling stage. The corresponding strongest
radial improvements occur near 0.35 and 0.71. The Parameter 1 Cycle 3 · Cooling stage SMA change is a
small 0.13% increase, concentrated near radius 0.38, so this region remains a
monitored boundary for the next candidate rather than a closed claim. The
machine-readable localization is recorded in
[HRO_COMPOSITE_CANDIDATE_DELTA_LOCALIZATION.md](HRO_COMPOSITE_CANDIDATE_DELTA_LOCALIZATION.md).

## HTF propagation diagnosis

The selected composite continuation's fixed historical three-cycle replay has
small pooled HTF improvements: **0.11%** on Cycle 3 · Heat-rejection stage and **0.18%** on Cycle 3 · Cooling stage.
Material-stratified changes are mixed: Parameter 1 regresses **0.56%** and **0.30%**,
while Parameter 2 improves **0.23%** and **0.38%**, respectively. The time-resolved
deltas place the largest residual regressions near normalized time **0.10–0.14**;
the strongest improvements are near the end of the stage. The largest radial
regressions are small (**0.01–0.02 K**) near the center-side boundary, while
improvements tend toward the outer boundary. Thus this candidate does not show
a broad late-time HTF regression, but its held-out material effects are not
uniform and do not establish generalization.

A separate propagation audit of the earlier `fluid_separated_balanced`
checkpoint localizes the large absolute Cycle 3 · Cooling stage Parameter 2 error to a distinct pattern:
HTF4 boundary-state RMSE **2.613 K**, entry-field RMSE **1.118 K**, late-field
RMSE **1.057 K**, with its time-profile peak at normalized time **0.041** and
radial position **0.98**. This is a historical diagnostic for that checkpoint,
not a causal attribution to the composite candidate. The six-row state-memory
correlations are descriptive only; exact cycle-6 restart replay excludes a
replay mismatch but does not resolve the physical ownership of hidden memory.
The corresponding machine-readable records are
[the composite candidate delta audit](../evidence/local_studies/hro_composite_candidate_delta_20261127_r1/analysis.json),
[the HTF stage propagation audit](../evidence/local_studies/hro_htf_stage_propagation_20261126_r2/summary.json),
and [the HTF memory diagnostic](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/htf_propagation_diagnostic.json).

## Early outer-radial HTF follow-up

A six-branch continuation started from `composite_projection_010` and targeted
the `Cycle 2 · Cooling stage` HTF proxy over normalized time `1/49..0.20` and radius
`0.80..1.00`. Strength **0.05** passed the internal state, entry, material and
three-seed gates, reducing the proxy validation error by **27.85%** with a
maximum state-block change of **+4.86%**. Strength **0.10** reduced the proxy
error by **33.50%** but exceeded the state gate at **+5.67%** and was rejected.

The selected 0.05 branch was then replayed on the historical fixed
three-cycle cohort. It reduced the targeted Cycle 3 · Cooling stage early-outer HTF window by
**22.89%**, but increased full Cycle 3 · Cooling stage HTF future RMSE by **2.43%** and entry RMSE
by **3.44%**. This is a local diagnostic branch, not a global improvement or a
default-model promotion. The complete record is
[HRO_HTF_EARLY_OUTER_RESULTS.md](HRO_HTF_EARLY_OUTER_RESULTS.md), with the
machine-readable screen and post-selection evidence in
`hro_htf_early_outer_screen_20261128_r1` and
`hro_htf_early_outer_postselection_20261128_r1`.

A time/radius audit then found that internal Cycle 2 · Cooling stage mid-time full-radius HTF RMSE
increased by **35.7%** for Parameter 1 and **38.7%** for Parameter 2 while full-future RMSE
fell; the descriptive historical Cycle 3 · Cooling stage mid-time increase was **26.4%** and
**22.1%**, respectively. Mid-time regression occurred in all six seed-by-
material comparisons in both cohorts. The aggregate entry gate also concealed a
material-specific Cycle 2 · Cooling stage HTF entry change of **−10.9%** for Parameter 1 versus **+10.7%**
for Parameter 2. Future screens therefore need per-material entry and mid-time gates.
Historical test results are not used for future selection. The machine-readable audit is in
`hro_htf_early_outer_tradeoff_20261128_r1`.

## HTF 误差传播诊断

复合续训候选在固定历史第三循环回放中的 HTF 分组均值小幅改善：Cycle 3 · Heat-rejection stage 为
**0.11%**，Cycle 3 · Cooling stage 为 **0.18%**。按材料分层后方向并不一致：Parameter 1 分别退步
**0.56%**、**0.30%**，Parameter 2 分别改善 **0.23%**、**0.38%**。按时间分解，
较大的残余退步位于归一化时间 **0.10–0.14** 附近，最强改善位于阶段末端。
径向退步很小（**0.01–0.02 K**），集中在中心侧边界；改善则更多出现在外侧。
因此，当前候选没有显示广泛的后段 HTF 回归，但封存历史材料上的表现并不
一致，不能据此宣称泛化。

对较早 `fluid_separated_balanced` 检查点的另一项传播审计显示，较大的绝对
Cycle 3 · Cooling stage Parameter 2 误差呈现不同形态：HTF4 边界状态 RMSE 为 **2.613 K**，入口场
RMSE 为 **1.118 K**，后段场 RMSE 为 **1.057 K**；时间剖面峰值位于归一化
时间 **0.041**、径向位置 **0.98**。这是旧检查点的历史诊断，不是对复合候选
的因果归因。六行状态—记忆相关仅为描述性结果；第六循环重启的精确回放可以
排除实现层回放不一致，但不能确定隐藏记忆的物理归属。机器可读记录见
[复合候选差分审计](../evidence/local_studies/hro_composite_candidate_delta_20261127_r1/analysis.json)、
[HTF 阶段传播审计](../evidence/local_studies/hro_htf_stage_propagation_20261126_r2/summary.json)
和 [HTF 记忆诊断](../evidence/local_studies/hro_temporal_channel_confirmation_20261123/htf_propagation_diagnostic.json)。

## 早段外侧 HTF 后续筛选

从 `composite_projection_010` 出发的六分支续训将代理目标限定为 `Cycle 2 · Cooling stage` 的
HTF、归一化时间 `1/49..0.20` 和半径 `0.80..1.00`。强度 **0.05** 通过状态、
入口、材料和三种子门禁，代理验证误差下降 **27.85%**，最大状态块变化为
**+4.86%**。强度 **0.10** 虽下降 **33.50%**，但状态块退步 **+5.67%**，超过
5% 门限而拒绝。

获选分支的历史固定三循环回放显示，目标 `Cycle 3 · Cooling stage` 早段外侧 HTF 窗口下降
**22.89%**，但完整 `Cycle 3 · Cooling stage` HTF future RMSE 上升 **2.43%**，入口 RMSE 上升
**3.44%**。该分支只能作为局部诊断检查点，不能作为全局提升或默认模型。完整
记录见 [HRO_HTF_EARLY_OUTER_RESULTS.md](HRO_HTF_EARLY_OUTER_RESULTS.md)，机器
可读证据位于 `hro_htf_early_outer_screen_20261128_r1` 和
`hro_htf_early_outer_postselection_20261128_r1`。

时间—径向审计进一步发现：内部验证 `Cycle 2 · Cooling stage` 的中段全半径 HTF RMSE 在 Parameter 1、
Parameter 2 分别增加 **35.7%**、**38.7%**，而全 future RMSE 下降；描述性历史
`Cycle 3 · Cooling stage` 中段分别增加 **26.4%**、**22.1%**。两组数据中，六个材料—种子比较
的中段误差均上升。历史测试集只用于描述，不用于后续候选选择。机器可读时间
窗记录位于 `hro_htf_early_outer_tradeoff_20261128_r1`。整体入口门禁还掩盖了
材料差异：内部 `Cycle 2 · Cooling stage` HTF 入口 Parameter 1 下降 **10.9%**，Parameter 2 却上升 **10.7%**。
下一轮应同时设置逐材料入口和中段门禁。

The current machine-readable boundary is recorded in [readiness.json](../evidence/local_studies/project_readiness_20261130_r129/readiness.json). The terminal-memory record is [summary.json](../evidence/local_studies/hro_composite_terminal_profile_20261127_r4/summary.json). The evidence contains zero new physical-solver calls. The historical test cohort is opened only for post-selection audits.

The matched-control early-outer HTF continuation is now audited on the internal
split. The auxiliary branch used exactly the same per-seed checkpoint, optimizer
state, RNG state, and 120-step case/time/position sampling sequence as ordinary
continuation. It reduced early-outer HTF RMSE by **18.87%**, but increased
mid-time full-radius and outer-radius HTF RMSE by **53.60%** and **77.03%**;
HTF entry increased **12.14%** and Parameter 1/Parameter 2 future-field errors increased
**0.35%**/**0.26%**. The candidate failed the stricter per-seed and per-material
gates and was rejected without opening the historical test cohort. See
[the matched-control result](HRO_HTF_EARLY_OUTER_MATCHED_RESULTS.md) and
`hro_htf_early_outer_matched_20261128_r6`.

带匹配对照的早段外侧 HTF 续训已在内部验证集完成审计。辅助分支与普通续训逐种子
使用完全相同的检查点、优化器状态、随机状态和 120 次 case/time/position 采样序列。
早段外侧 HTF RMSE 下降 **18.87%**，但中段全半径和外侧 HTF RMSE 分别增加
**53.60%**、**77.03%**；HTF 入口增加 **12.14%**，Parameter 1/Parameter 2 future 场分别
增加 **0.35%**/**0.26%**。候选未通过更严格的逐种子、逐材料门禁，在不打开历史
测试集的情况下拒绝。详见[匹配对照结果](HRO_HTF_EARLY_OUTER_MATCHED_RESULTS.md)
和 `hro_htf_early_outer_matched_20261128_r6`。

The checkpoint-only Cycle 3 · Cooling stage HTF gradient audit then localized the rejected
trade-off. At the composite source and matched-control checkpoints, the
early-outer HTF gradient had mean cosine **−0.728/−0.735** against the complete
Cycle 3 · Cooling stage HTF-future gradient across the three seeds. The mid-time HTF gradient had
mean cosine **0.929/0.925** against the same future objective. The matched
early-outer branch reduced its historical normalized early-outer RMSE by
**15.31%** relative to matched continuation, while increasing future RMSE by
**7.98%**, entry by **4.61%**, and mid-window RMSE by **24.57%**. Parameter
movement was concentrated in `transitions`, `memory_projection`, `decoder`,
and `recurrence`. The audit is diagnostic and records no new training or
solver calls. See [the Cycle 3 · Cooling stage HTF gradient report](HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md)
and `hro_c3s4_htf_gradient_localization_20261128_r1`.

随后进行的 Cycle 3 · Cooling stage HTF 检查点梯度审计定位了被拒候选的取舍。在复合来源和匹配普通
续训检查点上，早段外侧 HTF 梯度相对于完整 Cycle 3 · Cooling stage HTF future 梯度的三种子平均余弦
分别为 **−0.728/−0.735**。中段 HTF 梯度与同一 future 目标的平均余弦为
**0.929/0.925**。相对于匹配普通续训，早段外侧分支使历史归一化早段外侧 RMSE
下降 **15.31%**，但 future RMSE 上升 **7.98%**、入口上升 **4.61%**、中段
RMSE 上升 **24.57%**。参数变化主要集中在 `transitions`、`memory_projection`、
`decoder` 和 `recurrence`。该审计只作诊断，没有新增训练或物理求解。详见
[Cycle 3 · Cooling stage HTF 梯度报告](HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md) 和
`hro_c3s4_htf_gradient_localization_20261128_r1`。

The proposed `Cycle 2 · Cooling stage` all-radius mid-time HTF proxy was then audited on the
training split. Its gradient had mean cosine **0.680** against the complete
future HTF objective for all three seeds, while its cosine against the entry
objective was weak and mixed at **−0.046**. The early-outer and mid-time
objectives had negative cosine for all seeds with mean **−0.491**. This supports
the 0.02 mid-time candidate with joint and entry protection. The audit used no
validation or historical test scores and records zero training and solver calls.
See [the mid-proxy gradient report](HRO_HTF_MID_PROXY_GRADIENT.md) and
`hro_htf_mid_proxy_gradient_20261128_r1`.

随后在拟合集上审计了拟议的 `Cycle 2 · Cooling stage` 全半径中段 HTF 代理。该目标相对于完整 future
HTF 目标的三种子平均余弦为 **0.680**，相对于入口目标的余弦较弱且方向混合，为
**−0.046**。早段外侧与中段目标在三个种子上均为负余弦，平均为 **−0.491**。这
支持使用强度 0.02 的中段候选，同时保护联合和入口目标。审计没有使用验证或历史测试
分数，训练和物理求解均为 0 次。详见[中段代理梯度报告](HRO_HTF_MID_PROXY_GRADIENT.md)
和 `hro_htf_mid_proxy_gradient_20261128_r1`。

The proposed matched mid-time HTF screen has passed its source preflight. The
preflight confirms three seeds, six registered branches, 120 updates per branch,
the fixed fit/internal-validation split, saved checkpoints and optimizer states,
and zero physical-solver calls. The screen will use the identical random
sampling sequence for ordinary continuation and the auxiliary branch, protect
the joint and entry-field objectives, and apply per-seed, per-material
mid-window and future-field gates. The estimated foreground CPU budget is
**20–25 minutes**. No candidate is promoted automatically and the historical
test cohort remains sealed during screening. See the
[preflight record](../evidence/local_studies/hro_htf_mid_matched_protocol_20261128_r1/preflight.json)
and [registered protocol](../evidence/local_studies/hro_htf_mid_matched_protocol_20261128_r1/next_stage_protocol.json).

拟议的中段 HTF 匹配筛选已完成来源预检。预检确认三种子、六个拟议分支、每支 120
次更新、固定拟合/内部验证划分、保存的检查点与优化器状态，以及零物理求解调用。筛选
会使用与普通续训完全相同的随机采样序列，保护联合损失和入口场，并设置逐种子、逐材料
中段与 future 场门禁。预计前台 CPU 时间为 **20–25 分钟**；候选不会自动晋级，历史
测试集也不会在筛选阶段打开。来源记录见
[preflight.json](../evidence/local_studies/hro_htf_mid_matched_protocol_20261128_r1/preflight.json)
和 [next_stage_protocol.json](../evidence/local_studies/hro_htf_mid_matched_protocol_20261128_r1/next_stage_protocol.json)。

Before any approved radial-window continuation, the source bundle passes the read-only preflight command `python -m examples.hro_radial_composite_screen --preflight-only`. The preflight binds the three source checkpoints to the archived composite summary and reports one historical runner hash drift in `examples/hro_gradient_surgery_screen.py`. The current runner contains the committed radial-window extension, and a future run will record both the current source hash and the historical checkpoint binding.

在批准径向窗口续训前，来源包可通过只读预检命令 `python -m examples.hro_radial_composite_screen --preflight-only`。预检将三个来源检查点绑定到复合实验汇总，并报告 `examples/hro_gradient_surgery_screen.py` 存在一处历史运行器哈希漂移。当前运行器包含已提交的径向窗口扩展，后续运行协议会同时记录当前源码哈希和历史检查点绑定。

The persisted preflight record is [hro_radial_composite_preflight_20261127_r2/preflight.json](../evidence/local_studies/hro_radial_composite_preflight_20261127_r2/preflight.json).

预检证据保存在 [hro_radial_composite_preflight_20261127_r2/preflight.json](../evidence/local_studies/hro_radial_composite_preflight_20261127_r2/preflight.json)。

The archived delta-localization figure summarizes the same result across the two fixed third-cycle cases.

![Third-cycle SMA delta localization](../evidence/local_studies/hro_composite_candidate_delta_20261127_r1/delta_localization.png)

## Material-expert cooling stage readout diagnostic

The material-expert cooling stage decoder extension gives Parameter 1 and Parameter 2 separate
zero-initialized residual heads while freezing the state and transition path.
The six-branch screen reduced the internal Cycle 2 · Cooling stage mid-time HTF proxy by
**35.87%** and **34.67%** at scales 0.10 and 0.20, but failed the seed-wise
mid-time and material-future gates. The post-selection Cycle 3 · Cooling stage audit found
fit-joint versus future gradient cosines of **−0.755** and **−0.748**, and
early-outer versus future cosines of **−0.530** and **−0.492**. Parameter 1 and Parameter 2
future gradients are exactly decoupled because their expert parameter blocks do
not overlap. The extension is therefore retained as a diagnostic architecture,
while the protected-state reference remains the default.

材料专家冷却阶段解码器扩展为 Parameter 1 和 Parameter 2 配置独立的零初始化残差头，同时冻结状态和转移路径。六分支筛选在强度 0.10 和 0.20
下使内部 Cycle 2 · Cooling stage 中段 HTF 代理下降 **35.87%** 和 **34.67%**，但未通过逐种子中段和逐材料 future 门禁。选择后 Cycle 3 · Cooling stage 审计得到拟合联合目标与
future 的梯度余弦为 **−0.755** 和 **−0.748**，早段外侧与 future 为 **−0.530** 和 **−0.492**。由于两个专家参数块互不重叠，Parameter 1 与 Parameter 2
future 梯度完全解耦。该扩展保留为诊断架构，状态保护参考继续作为默认方案。

Evidence is recorded in [the cooling stage adapter report](HRO_COOLING_STAGE_HTF_ADAPTER_RESULTS.md),
the [material-expert screen](../evidence/local_studies/hro_htf_stage4_material_expert_adapter_20261129_r1/summary.json),
and the [Cycle 3 · Cooling stage expert-gradient audit](../evidence/local_studies/hro_c3s4_expert_adapter_gradient_20261129_r1/results.json).

## Cycle 3 · Cooling stage transition and memory sensitivity

A checkpoint-only audit then measured gradients in the recurrence, memory
projection, memory FiLM and all five transition heads, followed by controlled
memory-reset rollouts on the two historical three-cycle cases. Early-outer HTF
and future HTF gradients were opposed in every seed. Their mean cosine was
**−0.969** in `memory_projection` and **−0.919** in the cycle-restart transition.
Mid and late HTF objectives aligned with future error, with mean memory-projection
cosines of **0.994** and **0.984**.

Zeroing memory before cycle-3 cooling stage increased Parameter 1/Parameter 2 late HTF RMSE by
**39.90%/57.91%** relative to persistent memory. The entry frame remained fixed
by the decoder's initial-value constraint. The effect decreased as the reset
moved earlier: the Parameter 2 late-error increase was **31.61%** when reset before
stage 3, **18.42%** before heat-rejection stage, **9.01%** before stage 1, and **3.87%** before
the stage-5 restart. These are sensitivity results over one historical case per
material, not a valid physical reset policy or a generalization claim.

Verification recomputed all three gradient rows and all 36 controlled rollouts.
Persistent replay matched the ordinary model forward exactly. The run made zero
training and physical-solver calls, and no candidate was selected or promoted.
See the [detailed Cycle 3 · Cooling stage gradient and memory report](HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md)
and [machine-readable audit](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261130_r4/results.json).

## Cycle 3 · Cooling stage 转移与记忆敏感性

随后对循环单元、记忆投影、记忆 FiLM 及五个转移头测量梯度，并在两个历史三循环工况上
进行受控记忆清零回放。所有种子上的早段外侧 HTF 与 future HTF 梯度均相反；它们在
`memory_projection` 和 cycle 重启转移上的平均余弦分别为 **−0.969** 和 **−0.919**。
中段和后段 HTF 目标则与 future 误差对齐，记忆投影上的平均余弦分别为 **0.994** 和
**0.984**。

相对持续记忆，cycle 3 cooling stage 前清零使 Parameter 1/Parameter 2 后段 HTF RMSE 增加 **39.90%/57.91%**。
解码器的初始值约束使入口帧保持不变。清零位置越早，影响越小：stage 3 前清零时 Parameter 2
后段误差增加 **31.61%**，heat-rejection stage 前 **18.42%**，stage 1 前 **9.01%**，stage 5 重启前
**3.87%**。这些结果来自每种材料一个历史工况的敏感性分析，不代表物理有效的重启策略，
也不能作为泛化结论。

验证重新计算了三个梯度记录和全部 36 组受控回放，持续记忆回放与标准模型 forward 完全
一致。该审计没有训练或物理求解，也未选择或晋级候选。详见
[Cycle 3 · Cooling stage 梯度与记忆报告](HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md)和
[机器可读审计](../evidence/local_studies/hro_c3s4_transition_memory_audit_20261130_r4/results.json)。

A prediction-space follow-up blended the saved early-outer correction with the
composite source using a causal ramp that is exactly zero at entry. The grid
covered five blend amplitudes and five ramp durations. The strongest pooled
future reduction was **0.72%**, accompanied by a **4.98%** mid-window increase,
and every tested blend failed at least one material- or seed-wise future
non-regression check. The diagnostic does not justify a post-processing gate
or a default-model change. A trained transition-aware gate would require its
own internal screen and the same strict gates.

随后在预测空间中把已保存的早段外侧修正与复合来源做因果时间斜坡混合，并保证入口时刻修正严格为零。
共测试 5 个混合幅度和 5 个斜坡时长。最强的聚合 future 下降为 **0.72%**，同时中段误差增加 **4.98%**，所有组合至少有一个
逐材料或逐种子 future 不退步门禁失败。该诊断不支持直接后处理门控，也不改变默认模型。若实现可训练的转移感知门控，仍需独立内筛选并保留相同严格门禁。

The machine-readable time-gate audit is
[here](../evidence/local_studies/hro_htf_early_outer_time_gate_20261130_r1/results.json).

## Parameter-conditioned readout update (1 December 2026)

The archive contains **Material Parameter Set 1** and **Material Parameter Set 2**,
shown as Parameter 1 and Parameter 2. A joint cooling stage SMA residual readout passed its
three-seed internal screen with exact state and protected-head invariance. Its
post-selection Cycle 3 · Cooling stage replay reduced SMA field RMSE by **2.29%** for Parameter 1
and **5.86%** for Parameter 2 while leaving HTF RMSE exactly unchanged. This
uses one previously opened historical three-cycle case per group, so it remains
a local diagnostic candidate and is not independent transfer evidence.

The cooling stage HTF time-gated head bank did not pass as a joint candidate. Its
corrected leave-one-condition-out audit improved late HTF error in 3/5 folds for
Parameter 1 and 4/5 for Parameter 2, but each group had a severe held-out
regression. The overall gate failed and the default model remains unchanged.
The compatible expansion archive provides ten two-cycle conditions (five per
group) and two historical three-cycle cases (one per group); it provides no
independent third parameter group. Do not create a third group by relabeling or
splitting these sparse conditions.

The preferred display is **Material Parameter Set 1/2** at first mention and
**Parameter 1/2** in figures. The runtime router accepts an explicit label and
feature mapping, but each route still needs a trained adapter and a feature
vector compatible with the current two-dimensional material context. A larger
study needs more compatible data and an updated conditioning protocol. See
the [parameter-set readout audit](HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md)
for the full architecture, results, and evidence boundaries.

## 参数条件读出更新（2026 年 12 月 1 日）

当前归档含 **Material Parameter Set 1** 和 **Material Parameter Set 2**，展示名称为
Parameter 1 和 Parameter 2。联合冷却阶段 SMA 残差读出头通过了三种子内部筛选，状态及受保护读出头
保持精确不变。选择后的 Cycle 3 · Cooling stage 回放显示，Parameter 1 和 Parameter 2 的 SMA 场 RMSE
分别降低 **2.29%** 和 **5.86%**，HTF RMSE 精确不变。该回放使用每组一个此前已打开的
历史三循环工况，因此仍是本地诊断候选，不能作为独立迁移证据。

冷却阶段 HTF 时间门读出头未能作为联合候选通过门槛。修正后的留一工况交叉验证显示，
Parameter 1 的后段 HTF 在 5 折中改善 3 折，Parameter 2 改善 4 折，但每组都存在一个
严重留出退步工况。总体门槛失败，默认模型保持不变。兼容扩展归档包含 10 个两循环工况
（每组 5 个）和 2 个历史三循环工况（每组 1 个），不含独立的第三个参数组。不要通过
重新命名或拆分这些稀疏工况来创建第三组。

建议首次写作使用 **Material Parameter Set 1/2**，图例简写为 **Parameter 1/2**。
推理路由器接受显式标签和特征映射，但每条路由仍需要已训练的适配器，以及与当前二维材料
条件空间兼容的特征向量。扩大研究需要更多兼容数据和更新后的条件编码协议。完整架构、
结果和证据边界见[参数集读出审计](HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md)。

Open boundaries remain unseen-material and independent-grid generalization, long-horizon physical truth, hidden-state storage ownership, port-level energy closure, new-design solver confirmation, independent experiment or FE validation, default-model promotion, and public-release review.
