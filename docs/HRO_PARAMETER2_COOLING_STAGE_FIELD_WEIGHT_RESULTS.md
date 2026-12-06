# Parameter 2 cooling stage field-weight screen / Parameter 2 冷却阶段场权重筛选

The HTF propagation audit identified a material-specific Cycle 3 · Cooling stage transition error. This low-cost screen increased only the Parameter 2 cooling stage field-supervision weight to **1.5** or **2.0** while retaining the selected fluid decoder and the fixed six-case fit split, two validation cases, one seed and 80 updates. No physical solver call was made.

HTF 传播审计发现了材料特异的 Cycle 3 · Cooling stage 转移误差。该项低成本筛选只将 Parameter 2 冷却阶段场监督权重提高到 **1.5** 或 **2.0**，保持选定的流体解码器、固定 6 个拟合工况、2 个验证工况、1 个种子和 80 次更新。没有调用物理求解器。

| Candidate / 候选 | Max state regression / 最大状态退步 | Late SMA change / 后段 SMA 变化 | Parameter 2 combined field change / Parameter 2 综合场变化 | Decision / 决策 |
|---|---:|---:|---:|---|
| Control | 0.0% | 0.0% | 0.0% | Reference |
| Parameter 2 cooling stage weight 1.5 | 2.37% | +4.47% | +0.67% | Reject |
| Parameter 2 cooling stage weight 2.0 | 3.86% | +4.96% | +0.23% | Reject |

The material-targeted loss reduces Parameter 2 state errors in the internal validation snapshot, but it harms the shared late-SMA objective and fails the material-stratified field gate. Neither candidate is promoted or sent to three-seed confirmation.

材料定向损失降低了内部验证快照中的 Parameter 2 状态误差，但它破坏了共享后段 SMA 目标并失败材料分层场门。两个候选都不晋级，也不进入三种子确认。

The combined evidence now rules out both global HTF4 state amplification and isolated Parameter 2 cooling stage field amplification as safe fixes. The remaining low-cost path is a causal transition-aware residual or a material-conditional state/field objective that protects the SMA endpoint. It requires a new implementation and a fresh fixed-budget screen.

综合证据已经排除全局 HTF4 状态放大和单独 Parameter 2 冷却阶段场放大这两条安全修复路径。剩余的低成本方向是具备因果转移感知的残差，或能保护 SMA 端点的材料条件状态—场联合目标。这需要新的实现和新的固定预算筛选。

## Evidence / 证据

- [Screen summary](../evidence/experiments/hro_recas_stage4_field_weight_screen_20261126/summary.json)
- [Replay protocol](../evidence/experiments/hro_recas_stage4_field_weight_screen_20261126/protocol.json)
- [HTF stage propagation audit](HRO_HTF_STAGE_PROPAGATION_AUDIT.md)
- [Material-gated transition residual screen](HRO_PARAMETER2_TRANSITION_RESIDUAL_RESULTS.md)

Fresh training calls: **3**. Fresh physical solver calls: **0**.

新增训练调用：**3**。新增物理求解调用：**0**。
