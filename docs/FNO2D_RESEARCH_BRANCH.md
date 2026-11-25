# Two-dimensional space-time FNO branch / 二维时空 FNO 分支

The repository now contains a separate regular-grid two-dimensional Fourier neural operator prototype. It operates on a local-time × spatial grid and predicts the two temperature channels used by the field demonstrations.

仓库新增独立的规则网格二维 Fourier 神经算子原型。它在局部时间 × 空间网格上运行，预测场演示使用的两类温度通道。

## Architecture / 架构

`SpaceTimeFNO2d` uses the following structure.

`[initial SMA/HTF entry field, time coordinate, space coordinate] → 1×1 lift → 3 spectral residual blocks → 1×1 projection → time-gated field correction`

`[初始 SMA/HTF 入口场、时间坐标、空间坐标] → 1×1 升维 → 3 个频谱残差块 → 1×1 投影 → 时间门控场修正`

Each spectral block keeps low temporal and spatial Fourier modes, includes separate positive and negative temporal frequencies, and adds a local `1×1` residual path. A nine-dimensional condition vector is projected into the hidden width. The output at local time zero is exactly the supplied entry field.

每个频谱块保留低频时间和空间模态，使用正负时间频率的独立参数，并加入局部 `1×1` 残差路径。9 维条件向量投影到隐藏宽度。局部时间为零时，输出严格等于给定入口场。

The prototype requires uniform time and spatial grids. It is a research branch for regular-grid operator comparison. The validated HRO remains the project default.

该原型要求均匀时间和空间网格，用于规则网格算子对照。已验证的 HRO 继续作为项目默认模型。

## Verification / 验证

The deterministic architecture check reports shape, parameter count and exact-entry error in [summary.json](../evidence/local_studies/fno2d_prototype_20261124/summary.json). The check uses random tensors, performs no training and calls no physical solver.

确定性架构检查在 [summary.json](../evidence/local_studies/fno2d_prototype_20261124/summary.json) 中记录输出形状、参数量和入口误差。检查使用随机张量，不训练模型，也不调用物理求解器。

```bash
python -m examples.verify_fno2d_prototype \
  --output evidence/local_studies/fno2d_prototype_20261124
```

An observed-entry exploratory fit has now been run on 32 training fields and 20 held-out fields. Raw pressure-scale conditioning stalled at **5.197 K** held-out RMSE. Fitting the condition normalization on the training fields reduced the single-seed 150-update RMSE to **3.194 K**, compared with **5.200 K** for persistence. A three-seed 150-update confirmation gives **3.892 ± 0.414 K**, with SMA and HTF RMSE of **4.932 ± 0.573 K** and **2.440 ± 0.213 K**. A single-seed 300-update diagnostic reaches **2.490 K**. A same-split rank-16 POD/Ridge baseline reaches **1.091 K**, with SMA and HTF RMSE of **0.883 K** and **1.266 K**. The lower-error POD/Ridge result keeps FNO2D as an architecture branch and leaves it unpromoted. All checkpoints replay exactly, with the raw-scale failure preserved.

基于 32 段训练场和 20 段留出场，已完成入口观测条件探索训练。直接使用压力原始尺度时，留出场 RMSE 为 **5.197 K**。在训练场上拟合条件标准化后，单种子 150 次更新 RMSE 降至 **3.194 K**，持久化入口基线为 **5.200 K**。三种子 150 次更新确认结果为 **3.892 ± 0.414 K**，SMA 和 HTF 留出 RMSE 分别为 **4.932 ± 0.573 K** 和 **2.440 ± 0.213 K**。单种子 300 次更新诊断达到 **2.490 K**。同一划分上的 rank-16 POD/Ridge 基线达到 **1.091 K**，SMA 和 HTF 分别为 **0.883 K** 和 **1.266 K**。由于 POD/Ridge 误差更低，FNO2D 保留为架构研究分支，暂不晋级。所有检查点均精确回放，原始尺度失败结果继续保留。

The branch still requires a larger case-level training protocol, held-out field evaluation under a frozen selection rule, material and grid transfer tests, and comparisons with DeepONet and the current spatial Fourier baseline before any deployment claim. The three-seed record is in [fno2d_confirmation_20261124/summary.json](../evidence/local_studies/fno2d_confirmation_20261124/summary.json), and the same-split POD/Ridge comparison is in [fno2d_pod_comparison_20261124/summary.json](../evidence/local_studies/fno2d_pod_comparison_20261124/summary.json).

该分支仍需工况级训练协议、留出场评价、材料与网格迁移测试，以及与 POD/Ridge、DeepONet 和现有空间 Fourier 基线的对照，之后才可形成精度结论。

A read-only material-stratified audit of the saved observed-entry checkpoints gives FNO2D future-field RMSE of **2.652 K** for recA and **4.883 K** for recAS. Both improve on the corresponding persistence baselines of **3.887 K** and **6.331 K**, while recAS SMA remains the limiting channel. This is evidence on the recorded test materials and does not establish unseen-material transfer. The evidence is in [operator material stratification](OPERATOR_MATERIAL_STRATIFIED_AUDIT.md).

对保存的入口观测检查点进行只读材料分层审计，FNO2D 的 recA 和 recAS 未来场 RMSE 分别为 **2.652 K** 和 **4.883 K**。两者均优于对应持久化基线 **3.887 K** 和 **6.331 K**，但 recAS SMA 仍是主要限制通道。该结果只覆盖已记录测试材料，不能建立未见材料迁移结论。证据见[算子材料分层审计](OPERATOR_MATERIAL_STRATIFIED_AUDIT.md)。
