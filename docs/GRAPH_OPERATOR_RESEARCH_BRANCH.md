# Graph operator research branch / 图消息传递算子研究分支

The repository now includes `PathGraphSpaceTimeOperator`, a separate graph-message-passing prototype for the radial field. Each local-time slice is represented on a path graph whose nodes are radial positions. Degree-normalized neighbor messages are combined with node projections, while time and space coordinates and the conditioning vector are injected before message passing.

仓库新增 `PathGraphSpaceTimeOperator` 图消息传递原型，用于径向场。每个局部时间切片表示为径向位置构成的路径图。节点投影与按度归一化的邻居消息结合，时间、空间坐标和条件向量在消息传递前注入。

The operator accepts nonuniform increasing grids and preserves the supplied entry field exactly at local time zero through a gated residual output. It is an architecture contract only. No training or accuracy claim has been made, and the validated HRO remains the project default.

该算子接受非均匀递增网格，并通过门控残差输出严格保留局部时间零点的入口场。当前仅完成架构契约，没有进行训练或精度声明，已验证 HRO 继续作为项目默认模型。

The contract is covered by [test_graph_operator.py](../SciML/tests/test_graph_operator.py). This branch is retained for later same-split comparison with POD/Ridge, DeepONet and FNO2D.

## Existing-data confirmation / 现有数据确认

A three-seed, 150-update observed-entry experiment uses the same 32-field training and 20-field held-out split as the FNO2D branch. The graph operator reaches **2.958 ± 0.171 K** held-out field RMSE, compared with **5.200 K** persistence. SMA and HTF RMSE are **3.140 ± 0.320 K** and **2.757 ± 0.002 K**. The entry field is exact by construction. FNO2D and POD/Ridge use different architectures and training histories, so this is a branch-level comparison rather than a universal ranking.

三种子、每种子 150 次更新的入口观测实验使用与 FNO2D 分支相同的 32 段训练场和 20 段留出场。图算子留出场 RMSE 为 **2.958 ± 0.171 K**，持久化入口基线为 **5.200 K**。SMA 和 HTF RMSE 分别为 **3.140 ± 0.320 K** 和 **2.757 ± 0.002 K**，入口场按结构严格保持。FNO2D 和 POD/Ridge 使用不同架构和训练历史，因此这里只做分支级对照，不给出普适排序。

The aggregate evidence is [summary.json](../evidence/experiments/graph_operator_confirmation_20261124/summary.json). Checkpoints and predictions remain local research artifacts under the ignored experiment directory.

The reconciled branch table is [comparison.json](../evidence/local_studies/operator_branch_comparison_20261124/comparison.json). It places Persistence, POD/Ridge, FNO2D and the graph operator on the same 32/20 observed-entry split. POD/Ridge remains the lower-error reference, while the neural branches are retained for architectural development.

A read-only material-stratified audit gives Graph future-field RMSE of **2.008 K** for Parameter 1 and **3.718 K** for Parameter 2, compared with persistence values of **3.887 K** and **6.331 K**. The Parameter 2 result is still a recorded-material diagnostic and does not establish unseen-material transfer. The evidence is in [operator material stratification](OPERATOR_MATERIAL_STRATIFIED_AUDIT.md).

A separate [nonuniform-grid diagnostic](../evidence/local_studies/graph_operator_nonuniform_grid_20261124/audit.json) queries the same graph checkpoint on an interpolated `linspace(0,1,101)^1.35` radial grid. The result tests implementation robustness only. It does not constitute independent-grid physical generalization because both entry fields and reference fields are interpolated from the existing uniform archive.
