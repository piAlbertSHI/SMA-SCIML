# HRO HTF stage propagation audit / HRO HTF 分阶段传播审计

The read-only audit isolates the HTF channel and follows the two fixed three-cycle cases through Cycle 1 · Heat-rejection stage, Cycle 1 · Cooling stage, Cycle 2 · Heat-rejection stage, Cycle 2 · Cooling stage, Cycle 3 · Heat-rejection stage and Cycle 3 · Cooling stage. It compares the protected-state control ensemble with the previously selected fluid-separated ensemble. The audit uses saved checkpoints and archived fields only.

该只读审计单独提取 HTF 通道，沿两个固定三循环工况追踪 Cycle 1 · Heat-rejection stage、Cycle 1 · Cooling stage、Cycle 2 · Heat-rejection stage、Cycle 2 · Cooling stage、Cycle 3 · Heat-rejection stage 和 Cycle 3 · Cooling stage。审计比较状态保护对照集成与此前选定的流体分离集成，只使用已保存检查点和归档场数据。

## Findings / 结果

| Material / 材料 | Endpoint / 端点 | Control late HTF / 对照后段 HTF | Fluid-separated late HTF / 流体分离后段 HTF | Change / 变化 |
|---|---:|---:|---:|---:|
| Parameter 1 | Cycle 3 · Cooling stage | 0.492 K | 0.390 K | −20.8% |
| Parameter 2 | Cycle 3 · Cooling stage | 0.938 K | 1.057 K | +12.7% |

The shared entrance spike is centered at normalized time about 0.04–0.06 across the exchange stages. The Cycle 3 · Cooling stage time-zero HTF entry error is much larger than the previous Cycle 3 · Heat-rejection stage entry for both materials, increasing from 0.172 to 0.615 K for Parameter 1 and from 0.403 to 1.118 K for Parameter 2 on the fluid-separated ensemble. This identifies the cooling stage entry state as the first point where the third-cycle field error becomes material dependent.

各交换阶段都出现共同的入口尖峰，归一化时间约为 0.04–0.06。流体分离集成中，Cycle 3 · Cooling stage 的 time-zero HTF 入口误差明显高于前一 Cycle 3 · Heat-rejection stage。Parameter 1 从 0.172 K 增至 0.615 K，Parameter 2 从 0.403 K 增至 1.118 K。这说明第三循环场误差出现材料差异的首个位置是冷却阶段的入口状态。

The late-time increase from Cycle 2 · Cooling stage to Cycle 3 · Cooling stage is 0.083 K for Parameter 1 and 0.184 K for Parameter 2 on the fluid-separated ensemble. The corresponding Cycle 3 · Cooling stage HTF state RMSE is 0.151 K for Parameter 1 and 2.613 K for Parameter 2. The Parameter 2 late plateau therefore tracks the cooling stage state transition error more closely than a global decoder-only correction.

流体分离集成中，Cycle 2 · Cooling stage 到 Cycle 3 · Cooling stage 的后段误差增加量为 Parameter 1 0.083 K、Parameter 2 0.184 K。对应的 Cycle 3 · Cooling stage HTF 状态 RMSE 为 Parameter 1 0.151 K、Parameter 2 2.613 K。因此 Parameter 2 的后段平台更接近冷却阶段状态转移误差，而不是全局解码器误差。

The selected fluid-separated branch lowers Parameter 1 Cycle 3 · Cooling stage HTF error and the Parameter 2 c1 field error, but it increases the Parameter 2 Cycle 3 · Cooling stage late profile. It remains a research checkpoint and is not promoted as a universal material-safe replacement. The next low-cost model screen should target the Cycle 3 · Cooling stage Parameter 2 HTF4 state block while retaining the existing state and entry gates.

选定的流体分离分支降低了 Parameter 1 的 Cycle 3 · Cooling stage HTF 误差，也降低了 Parameter 2 的 c1 场误差，但增加了 Parameter 2 的 Cycle 3 · Cooling stage 后段剖面误差。该分支继续作为研究检查点，不提升为对所有材料都安全的替代方案。下一轮低成本模型筛选应针对 Cycle 3 · Cooling stage Parameter 2 的 HTF4 状态块，同时保留现有状态门和入口门。

The follow-up HTF4 state-weight screen increased the HTF4 loss weight to 3.0 and 3.5. Both candidates reduced the internal HTF4 state error, but the light setting increased late SMA error by 0.29% and failed the material field gate. The moderate setting regressed the state gate by 5.68%. Both branches were rejected and the existing fluid-separated checkpoint was retained as a research reference.

后续 HTF4 状态权重筛选将损失权重提高到 3.0 和 3.5。两个候选都降低了内部 HTF4 状态误差，但轻量设置使后段 SMA 误差增加 0.29% 并失败材料场门，中等设置使状态门退步 5.68%。两个分支均被拒绝，现有流体分离检查点继续作为研究参考。

The earlier time–radius audit averaged both field channels. This audit selects the HTF channel before computing every metric, so its values are the appropriate evidence for the HTF-specific decision. Neither audit establishes causal attribution, independent material transfer or physical energy closure.

此前的时间—径向审计对两个场通道做了平均。本审计在计算每个指标前先选择 HTF 通道，因此本报告数值用于 HTF 专项决策。两项审计都不能建立因果归因、独立材料迁移或物理能量闭合。

## Evidence / 证据

- [Machine-readable audit](../evidence/local_studies/hro_htf_stage_propagation_20261126_r2/summary.json)
- [Replay protocol](../evidence/local_studies/hro_htf_stage_propagation_20261126_r2/protocol.json)
- [Readiness record](../evidence/local_studies/project_readiness_20261125_r50/readiness.json)
- [HTF4 state-weight screen](HRO_HTF4_STATE_WEIGHT_RESULTS.md)

Fresh training calls: **0**. Fresh physical solver calls: **0**.

新增训练调用：**0**。新增物理求解调用：**0**。
