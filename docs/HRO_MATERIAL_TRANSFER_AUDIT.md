# HRO material transfer audit / HRO 材料迁移审计

This audit tests whether the current Hierarchical Recurrent Operator transfers between the two archived material conditions when the target material is excluded from fitting. It uses the eight non-sealed HRO training cases, four cases per material, three seeds and 120 updates per fit. No physical solver is called.

本审计检验当前 Hierarchical Recurrent Operator 在排除目标材料拟合时能否在两个归档材料条件之间迁移。审计使用 8 个未封存 HRO 训练工况，每种材料 4 个工况，3 个种子，每次拟合 120 次更新，没有调用物理求解器。

## Directional result / 双向结果

| Direction / 方向 | Transfer combined future field / 迁移综合未来场 | Mixed-material reference / 混合材料参考 | Regression / 退化 |
|---|---:|---:|---:|
| Parameter 1 → Parameter 2 | 2.873 K | 1.006 K | +185.6% |
| Parameter 2 → Parameter 1 | 1.153 K | 0.522 K | +121.0% |

The mixed-material reference is contextual because it was trained on both materials. The directional gap is large in both directions, so the present HRO state representation does not provide evidence for material-holdout generalization.

混合材料参考属于上下文对照，因为它使用了两种材料训练。两个方向都出现明显迁移退化，因此当前 HRO 状态表示尚不能支持材料留一泛化结论。

## Case concentration / 工况集中位置

The Parameter 1 → Parameter 2 direction is dominated by the Parameter 2 case `confirm_temporal12_07_confirm50_recas_042_r32_t160_p1724_v1000_t2p8_1c_2c`, with a **217.3%** combined future-field regression. Its transfer SMA and HTF future-field RMSE are **5.203 K** and **4.075 K**. The Parameter 2 → Parameter 1 direction is worst on `confirm_temporal12_01_confirm50_reca_015_r32_t160_p0742_v1019_t2p4_1c_2c`, with a **141.8%** regression and transfer SMA and HTF future-field RMSE of **1.465 K** and **1.031 K**.

Parameter 1 → Parameter 2 方向主要受 `confirm_temporal12_07_confirm50_recas_042_r32_t160_p1724_v1000_t2p8_1c_2c` 影响，该工况综合未来场退化 **217.3%**，迁移 SMA 和 HTF 未来场 RMSE 分别为 **5.203 K** 和 **4.075 K**。Parameter 2 → Parameter 1 方向最差的是 `confirm_temporal12_01_confirm50_reca_015_r32_t160_p0742_v1019_t2p4_1c_2c`，退化 **141.8%**，迁移 SMA 和 HTF 未来场 RMSE 分别为 **1.465 K** 和 **1.031 K**。

The result is retained as a negative transfer branch. The mixed-material protected checkpoint remains the research default. A future repair should add an explicit material representation or a physically grounded material parameterization, then repeat the same two directional holdouts before any default change.

该结果作为材料迁移负面分支保留。混合材料状态保护检查点继续作为研究默认。后续修复需要加入显式材料表示或有物理依据的材料参数化，并在改变默认方案前重新执行相同的双向留一审计。

A zero-initialized, 0.25-scaled residual adapter was then screened with the same protocol. It reduced the maximum state regression to **4.65%**, while Parameter 1 and Parameter 2 combined future-field RMSE rose to **0.717 K** and **1.094 K**, and late SMA error rose **2.1%**. The adapter still failed entry, material-field and late-SMA gates, so it is also retained as a negative branch.

随后使用相同协议筛选了零初始化、幅度为 0.25 的残差适配器。该适配器将最大状态回归降至 **4.65%**，但 Parameter 1 和 Parameter 2 综合未来场 RMSE 仍升至 **0.717 K** 和 **1.094 K**，后期 SMA 误差上升 **2.1%**。该适配器仍未通过入口、材料场和后期 SMA 门，因此同样作为负面分支保留。

An explicit one-hot material-context branch was also implemented and screened on the same six-case fit and two-case validation split. It regressed the maximum state block by **10.0%**, increased late SMA error by **2.5%**, and raised the combined future-field RMSE for Parameter 1 from **0.661 K** to **0.737 K** and for Parameter 2 from **1.054 K** to **1.125 K**. Adding a material indicator alone is therefore insufficient for the current fixed-budget objective.

随后在相同的 6 工况拟合和 2 工况验证划分上实现并筛选了显式 one-hot 材料条件分支。该分支使最大状态块回归 **10.0%**，后期 SMA 误差上升 **2.5%**，Parameter 1 综合未来场 RMSE 从 **0.661 K** 增至 **0.737 K**，Parameter 2 从 **1.054 K** 增至 **1.125 K**。因此，在当前固定预算下，仅加入材料指示量不足以解决迁移问题。

## Evidence / 证据

- [Directional transfer audit](../evidence/local_studies/hro_material_transfer_20261126_r1/audit.json)
- [Case-level decomposition](../evidence/local_studies/hro_material_transfer_20261126_r2/audit.json)
- [Checkpoint replay](../evidence/local_studies/hro_material_transfer_20261126_r1/replay.json)
- [Material-context architecture screen](../evidence/local_studies/hro_material_context_screen_20261126_r2/audit.json)
- [Zero-initialized material residual screen](../evidence/local_studies/hro_material_context_screen_20261126_r3/audit.json)
