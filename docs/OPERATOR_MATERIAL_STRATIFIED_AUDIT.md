# Operator material-stratified audit / 算子材料分层审计

This read-only audit decomposes the existing observed-entry Graph and FNO2D test predictions by the two recorded materials. It reuses the four-case held-out cohort and all three saved seeds. No model is retrained and no physical solver is called.

本只读审计按两个已记录材料分解现有 Graph 和 FNO2D 入口观测测试预测。审计复用 4 个留出工况和全部 3 个保存种子，没有重新训练模型，也没有调用物理求解器。

| Branch / 分支 | Material / 材料 | Future field RMSE / 未来场 RMSE | Persistence / 持久化基线 | SMA / SMA 场 | HTF / HTF 场 |
|---|---|---:|---:|---:|---:|
| Graph | Parameter 1 | 2.008 K | 3.887 K | 1.948 K | 2.058 K |
| Graph | Parameter 2 | 3.718 K | 6.331 K | 4.040 K | 3.359 K |
| FNO2D | Parameter 1 | 2.652 K | 3.887 K | 3.304 K | 1.770 K |
| FNO2D | Parameter 2 | 4.883 K | 6.331 K | 6.217 K | 3.001 K |

Both neural operator branches improve on persistence for both recorded materials. Parameter 2 remains the difficult condition, especially for the SMA channel. These are observed-entry held-out diagnostics. They do not establish unseen-material transfer, autonomous multicycle rollout or independent-grid physical generalization.

两个神经算子分支在两种已记录材料上均优于持久化基线。Parameter 2 仍是困难材料条件，困难主要集中在 SMA 通道。这些结果属于入口观测留出诊断，不能建立未见材料迁移、自主多循环推演或独立网格物理泛化结论。

Evidence is stored in [audit.json](../evidence/local_studies/operator_material_stratified_20261126/audit.json). [Graph branch](GRAPH_OPERATOR_RESEARCH_BRANCH.md) and [FNO2D branch](FNO2D_RESEARCH_BRANCH.md) retain their original scope boundaries.

证据见 [audit.json](../evidence/local_studies/operator_material_stratified_20261126/audit.json)。[Graph 分支](GRAPH_OPERATOR_RESEARCH_BRANCH.md)和 [FNO2D 分支](FNO2D_RESEARCH_BRANCH.md)继续保留原有范围边界。
