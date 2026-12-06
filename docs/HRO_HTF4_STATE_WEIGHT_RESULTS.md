# HTF4 state-weight screen / HTF4 状态块权重筛选

The stage-propagation audit identified the Cycle 3 · Cooling stage Parameter 2 HTF4 state block as the main material-specific error source. A fixed-budget screen increased only the normalized HTF4 state-block weight from **1.0** to **3.0** or **3.5** on the existing fluid-separated decoder path. It used the same six fit cases, two validation cases, one seed and 80 updates for every candidate. No solver call was made.

阶段传播审计将 Cycle 3 · Cooling stage Parameter 2 的 HTF4 状态块定位为主要材料特异误差源。固定预算筛选在现有流体分离解码器路径上只将归一化 HTF4 状态块权重从 **1.0** 提高到 **3.0** 或 **3.5**。每个候选使用相同的 6 个拟合工况、2 个验证工况、1 个种子和 80 次更新。没有调用物理求解器。

| Candidate / 候选 | HTF4 state RMSE / HTF4 状态 RMSE | Max state regression / 最大状态退步 | Late SMA change / 后段 SMA 变化 | Material field gate / 材料场门 | Decision / 决策 |
|---|---:|---:|---:|---|---|
| Control | 0.199 K | 0.0% | 0.0% | Pass | Reference |
| Light, weight 3.0 | 0.166 K | 4.55% | +0.29% | Fail | Reject |
| Moderate, weight 3.5 | 0.161 K | 5.68% | +0.32% | Fail | Reject |

The increased weight lowers the internal HTF4 state error, but it shifts the shared objective enough to violate the late-SMA and material-stratified field gates. The moderate setting also exceeds the 5% state regression limit. Neither candidate is promoted or sent to three-seed confirmation.

提高权重可以降低内部 HTF4 状态误差，但共享目标发生偏移，导致后段 SMA 门和材料分层场门失败。中等权重还超过 5% 状态退步上限。两个候选都不晋级，也不进入三种子确认。

The failure supports the stage-propagation diagnosis. The Cycle 3 · Cooling stage Parameter 2 problem cannot be repaired safely by globally amplifying the HTF4 state loss. The next candidate must preserve the SMA state and material balance while targeting the Parameter 2 Cycle 3 · Cooling stage transition, which remains an open model-development task.

该失败结果支持分阶段传播诊断。全局放大 HTF4 状态损失不能安全修复 Cycle 3 · Cooling stage Parameter 2 问题。下一候选需要在保持 SMA 状态和材料平衡的同时，针对 Parameter 2 Cycle 3 · Cooling stage 转移进行改进，该项仍属于未完成的模型开发任务。

A separate material-targeted screen increased only the Parameter 2 cooling stage field weight to 1.5 or 2.0. Both candidates failed the late-SMA and material-stratified field gates, so material targeting at the field-loss level was also rejected.

另一轮材料定向筛选只将 Parameter 2 冷却阶段场权重提高到 1.5 或 2.0。两个候选均失败后段 SMA 门和材料分层场门，因此场损失层面的材料定向也被拒绝。

## Evidence / 证据

- [Screen summary](../evidence/experiments/hro_htf4_state_weight_screen_20261126/summary.json)
- [Replay protocol](../evidence/experiments/hro_htf4_state_weight_screen_20261126/protocol.json)
- [Stage propagation audit](HRO_HTF_STAGE_PROPAGATION_AUDIT.md)
- [Parameter 2 cooling stage field-weight screen](HRO_PARAMETER2_COOLING_STAGE_FIELD_WEIGHT_RESULTS.md)

Fresh training calls: **3**. Fresh physical solver calls: **0**.

新增训练调用：**3**。新增物理求解调用：**0**。
