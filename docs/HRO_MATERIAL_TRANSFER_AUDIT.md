# HRO material transfer audit / HRO 材料迁移审计

This audit tests whether the current Hierarchical Recurrent Operator transfers between the two archived material conditions when the target material is excluded from fitting. It uses the eight non-sealed HRO training cases, four cases per material, three seeds and 120 updates per fit. No physical solver is called.

本审计检验当前 Hierarchical Recurrent Operator 在排除目标材料拟合时能否在两个归档材料条件之间迁移。审计使用 8 个未封存 HRO 训练工况，每种材料 4 个工况，3 个种子，每次拟合 120 次更新，没有调用物理求解器。

## Directional result / 双向结果

| Direction / 方向 | Transfer combined future field / 迁移综合未来场 | Mixed-material reference / 混合材料参考 | Regression / 退化 |
|---|---:|---:|---:|
| recA → recAS | 2.873 K | 1.006 K | +185.6% |
| recAS → recA | 1.153 K | 0.522 K | +121.0% |

The mixed-material reference is contextual because it was trained on both materials. The directional gap is large in both directions, so the present HRO state representation does not provide evidence for material-holdout generalization.

混合材料参考属于上下文对照，因为它使用了两种材料训练。两个方向都出现明显迁移退化，因此当前 HRO 状态表示尚不能支持材料留一泛化结论。

## Case concentration / 工况集中位置

The recA → recAS direction is dominated by the recAS case `confirm_temporal12_07_confirm50_recas_042_r32_t160_p1724_v1000_t2p8_1c_2c`, with a **217.3%** combined future-field regression. Its transfer SMA and HTF future-field RMSE are **5.203 K** and **4.075 K**. The recAS → recA direction is worst on `confirm_temporal12_01_confirm50_reca_015_r32_t160_p0742_v1019_t2p4_1c_2c`, with a **141.8%** regression and transfer SMA and HTF future-field RMSE of **1.465 K** and **1.031 K**.

recA → recAS 方向主要受 `confirm_temporal12_07_confirm50_recas_042_r32_t160_p1724_v1000_t2p8_1c_2c` 影响，该工况综合未来场退化 **217.3%**，迁移 SMA 和 HTF 未来场 RMSE 分别为 **5.203 K** 和 **4.075 K**。recAS → recA 方向最差的是 `confirm_temporal12_01_confirm50_reca_015_r32_t160_p0742_v1019_t2p4_1c_2c`，退化 **141.8%**，迁移 SMA 和 HTF 未来场 RMSE 分别为 **1.465 K** 和 **1.031 K**。

The result is retained as a negative transfer branch. The mixed-material protected checkpoint remains the research default. A future repair should add an explicit material representation or a physically grounded material parameterization, then repeat the same two directional holdouts before any default change.

该结果作为材料迁移负面分支保留。混合材料状态保护检查点继续作为研究默认。后续修复需要加入显式材料表示或有物理依据的材料参数化，并在改变默认方案前重新执行相同的双向留一审计。

## Evidence / 证据

- [Directional transfer audit](../evidence/local_studies/hro_material_transfer_20261126_r1/audit.json)
- [Case-level decomposition](../evidence/local_studies/hro_material_transfer_20261126_r2/audit.json)
- [Checkpoint replay](../evidence/local_studies/hro_material_transfer_20261126_r1/replay.json)
