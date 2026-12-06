# HRO third-cycle material diagnostic / HRO 第三循环材料诊断

This audit compares the selected protected-state checkpoint with the formal HRO reference on the existing two-case third-cycle cohort. The protected checkpoint was fitted on six cases, while the formal reference uses its archived eight-case protocol. The comparison is therefore contextual and supports error diagnosis rather than an architecture-only claim.

该审计在已有两个第三循环工况上比较状态保护检查点和形式 HRO 参考。状态保护检查点使用 6 个工况拟合，形式参考使用归档的 8 工况协议。因此该比较用于误差诊断，不构成只改变架构的严格消融。

## Cycle 3 · Cooling stage material split / Cycle 3 · Cooling stage 材料分组

| Material / 材料 | Checkpoint / 检查点 | SMA state K | HTF2 state K | SMA field K | HTF field K |
|---|---|---:|---:|---:|---:|
| Parameter 1 | Protected-state | 1.071 | 0.070 | 1.446 | 0.571 |
| Parameter 1 | Formal reference | 1.013 | 0.076 | 1.440 | 0.474 |
| Parameter 2 | Protected-state | 1.105 | 0.250 | 1.590 | 1.003 |
| Parameter 2 | Formal reference | 1.218 | 0.334 | 1.739 | 0.988 |

The protected checkpoint improves Parameter 2 SMA state and field error relative to the contextual reference. Its Parameter 1 SMA field is similar, while Parameter 1 HTF field remains higher. The Parameter 2 HTF field is close to the reference despite a larger absolute error than Parameter 1. This identifies the remaining HTF trade-off as material-conditional rather than a uniform stage failure.

状态保护检查点相对于该参考改善了 Parameter 2 的 SMA 状态和场误差。Parameter 1 的 SMA 场接近参考，Parameter 1 的 HTF 场仍较高。Parameter 2 的 HTF 场接近参考，但绝对误差高于 Parameter 1。剩余 HTF 取舍具有材料条件性，不是所有阶段都统一退步。

## Stage pattern / 阶段模式

The internal validation field RMSE for the selected checkpoint is **0.820 K** at Cycle 1 · Heat-rejection stage, **0.629 K** at Cycle 1 · Cooling stage, **0.652 K** at Cycle 2 · Heat-rejection stage and **0.643 K** at Cycle 2 · Cooling stage. The post-selection third-cycle audit remains the difficult boundary, especially for Parameter 2 HTF and the Parameter 1 HTF comparison.

选定检查点在内部验证上的场 RMSE 为 Cycle 1 · Heat-rejection stage **0.820 K**、Cycle 1 · Cooling stage **0.629 K**、Cycle 2 · Heat-rejection stage **0.652 K**、Cycle 2 · Cooling stage **0.643 K**。选择后的第三循环审计仍是困难边界，尤其集中在 Parameter 2 HTF 以及 Parameter 1 的 HTF 对照。

## Next low-cost diagnostic / 下一步低成本诊断

The next protocol should keep the selected state protection and add a material-conditional HTF term only after fixing its coefficient before fitting. The comparison must retain both material rows, all four exchange stages, the third-cycle per-case rows and the energy boundary audit. A candidate can advance only if the HTF gain does not reopen the displacement or entry gates.

下一协议应保留状态保护，并在训练前固定系数后增加材料条件 HTF 项。比较必须继续保留两种材料、4 个换热阶段、第三循环逐工况行和能量边界审计。只有在 HTF 改善不重新触发位移或入口门禁时，候选才可继续推进。

The material-conditioned follow-up was completed with strong and refined weights. Strong weights reopened state safety, while refined weights preserved state safety but worsened the combined field and entry metrics. The branch is retained as a negative result in [HRO material-conditioned HTF weighting](HRO_MATERIAL_CONDITIONED_HTF.md).

材料条件后续已经完成强权重和轻权重筛选。强权重重新触发状态安全失败，轻权重保持状态安全但使合并场和入口指标退步。该支线作为负面结果保留在[材料条件 HTF 加权审计](HRO_MATERIAL_CONDITIONED_HTF.md)中。

The subsequent bidirectional material-holdout audit trained on four cases from one material and evaluated four cases from the other. The Parameter 1 → Parameter 2 transfer reached **2.873 K** combined future-field RMSE against **1.006 K** for the mixed-material reference. The Parameter 2 → Parameter 1 transfer reached **1.153 K** against **0.522 K**. The largest case-level regression was **217.3%** on the Parameter 2 case with radius 32 and thickness 160. This is direct evidence that the current state representation needs an explicit material-transfer mechanism before unseen-material claims can be made.

随后进行的双向材料留一审计使用一种材料的 4 个工况训练，并在另一种材料的 4 个工况上评估。Parameter 1 → Parameter 2 迁移的综合未来场 RMSE 为 **2.873 K**，混合材料参考为 **1.006 K**。Parameter 2 → Parameter 1 迁移为 **1.153 K**，参考为 **0.522 K**。逐工况最大退化为 **217.3%**，出现在半径 32、厚度 160 的 Parameter 2 工况。该结果直接说明当前状态表示需要显式材料迁移机制，才能讨论未见材料泛化。

## Evidence / 证据

- [Machine-readable material-stage diagnostic](../evidence/local_studies/hro_protected_state_confirmation_20261123/material_stage_diagnostics.json)
- [Post-selection test audit](../evidence/local_studies/hro_protected_state_confirmation_20261123/test_audit.json)
- [Energy boundary audit](HRO_ENERGY_BOUNDARY_AUDIT.md)
- [Bidirectional material transfer audit](HRO_MATERIAL_TRANSFER_AUDIT.md)
