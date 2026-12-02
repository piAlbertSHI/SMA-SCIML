# Two-dimensional space-time FNO branch / 二维时空 FNO 分支

The repository now contains a separate regular-grid two-dimensional Fourier neural operator prototype. It operates on a local-time × spatial grid and predicts the two temperature channels used by the field demonstrations.

仓库新增独立的规则网格二维 Fourier 神经算子原型。它在局部时间 × 空间网格上运行，预测场演示使用的两类温度通道。

## Architecture / 架构

`SpaceTimeFNO2d` uses the following structure.

`[initial SMA/HTF entry field, time coordinate, space coordinate] → 1×1 lift → 3 spectral residual blocks → 1×1 projection → time-gated field correction`

`[初始 SMA/HTF 入口场、时间坐标、空间坐标] → 1×1 升维 → 3 个频谱残差块 → 1×1 投影 → 时间门控场修正`

Each spectral block keeps low temporal and spatial Fourier modes, includes separate positive and negative temporal frequencies, and adds a local `1×1` residual path. The condition width is configurable. The prototype architecture check uses nine archived controls; the observed-entry training protocol adds two stage indicators and therefore uses 11 condition values. The output at local time zero is exactly the supplied entry field.

每个频谱块保留低频时间和空间模态，使用正负时间频率的独立参数，并加入局部 `1×1` 残差路径。条件维度可配置。原型架构检查使用 9 个归档控制量；入口观测训练协议再加入 2 个阶段指示量，因此实际训练输入为 11 维条件。局部时间为零时，输出严格等于给定入口场。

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

The earlier three-seed fixed-split screen is now complemented by a four-fold, case-grouped capacity comparison using only the eight archived training cases. Its reference FNO2D reached **3.518 ± 0.271 K** pooled out-of-fold field RMSE, while same-fold POD/Ridge reached **1.685 K**. The result supports retaining the reference configuration within this small FNO2D family, but does not support promoting FNO2D over the low-rank baseline. See the [case-grouped report](FNO2D_CASE_CV_20261201.md).

此前的三种子固定划分筛选现由一项四折、按工况分组的容量对照补充；该对照只使用归档训练集中的 8 个工况。参考 FNO2D 的汇总折外全场 RMSE 为 **3.518 ± 0.271 K**，同折 POD/Ridge 为 **1.685 K**。该结果只支持在小规模 FNO2D 候选中保留参考结构，不能据此让 FNO2D 替代低秩基线。详见[按工况分组报告](FNO2D_CASE_CV_20261201.md)。

The case-grouped comparison is now extended to a dense field MLP, an end-to-end DeepONet and a Fourier-feature coordinate operator on the same eight cases, folds, seeds and 150-update budget. Their full-field RMSE values are **0.840 ± 0.019 K**, **1.014 ± 0.013 K** and **0.867 ± 0.021 K**, respectively; each is below the matched POD/Ridge score of **1.685 K**. The additional operator baselines standardize entry fields using training-fold statistics, while the existing FNO2D pipeline passes entry temperatures in raw units, so the result is a matched-data and update-budget screen rather than a pure architecture ablation. See the [full comparison](OPERATOR_CASE_GROUPED_PARITY_20261201.md).

Independent material and mesh truth and a genuinely untouched confirmation cohort remain open. The fixed-split held-out reports above are historical evidence and were not used in the new capacity selections.

按工况分组的对照现已扩展至稠密场 MLP、端到端 DeepONet 和 Fourier 特征坐标算子，使用同一组 8 个工况、折分、种子和每次 150 次更新。三者的全场 RMSE 分别为 **0.840 ± 0.019 K**、**1.014 ± 0.013 K** 和 **0.867 ± 0.021 K**，均低于同折 POD/Ridge 的 **1.685 K**。新增算子基线按训练折统计量标准化入口场，而已有 FNO2D 流程仍使用原始单位入口温度，因此这是匹配数据与更新预算的筛选，不是纯架构消融。详见[完整对照](OPERATOR_CASE_GROUPED_PARITY_20261201.md)。

独立材料和网格真值，以及真正未触碰的确认队列，仍未补齐。上述固定划分留出报告属于历史证据，没有用于新的容量筛选。

A read-only material-stratified audit of the saved observed-entry checkpoints gives FNO2D future-field RMSE of **2.652 K** for Parameter 1 and **4.883 K** for Parameter 2. Both improve on the corresponding persistence baselines of **3.887 K** and **6.331 K**, while Parameter 2 SMA remains the limiting channel. This is evidence on the recorded test materials and does not establish unseen-material transfer. The evidence is in [operator material stratification](OPERATOR_MATERIAL_STRATIFIED_AUDIT.md).

对保存的入口观测检查点进行只读材料分层审计，FNO2D 的 Parameter 1 和 Parameter 2 未来场 RMSE 分别为 **2.652 K** 和 **4.883 K**。两者均优于对应持久化基线 **3.887 K** 和 **6.331 K**，但 Parameter 2 SMA 仍是主要限制通道。该结果只覆盖已记录测试材料，不能建立未见材料迁移结论。证据见[算子材料分层审计](OPERATOR_MATERIAL_STRATIFIED_AUDIT.md)。

## Uniform-grid resolution diagnostic / 均匀网格分辨率诊断

The three saved checkpoints were reloaded without fitting and evaluated on 51-, 101- and 201-point uniform spatial grids. Entry fields and labels were linearly interpolated from the recorded 101-point grid, so this is a numerical-resolution diagnostic rather than an independent mesh test. Full-field RMSE is **3.883 ± 0.414 K**, **3.892 ± 0.414 K** and **3.900 ± 0.414 K** for 51, 101 and 201 points. Relative to 101 points, the changes are **−0.22%** and **+0.20%**. The exact entry contract remains zero at all three resolutions.

三份已保存 checkpoint 在不重新拟合的条件下，分别使用 51、101 和 201 个均匀空间点回放。入口场和标签均由记录的 101 点网格线性插值得到，因此这是数值分辨率诊断，不是独立网格测试。三种分辨率的全场 RMSE 分别为 **3.883 ± 0.414 K**、**3.892 ± 0.414 K** 和 **3.900 ± 0.414 K**。相对于 101 点，变化为 **−0.22%** 和 **+0.20%**。三种分辨率的精确入口契约均保持为零。

The machine-readable record is [fno2d resolution transfer](../evidence/local_studies/fno2d_resolution_transfer_20261127_r2/summary.json), and the read-only audit entry point is [audit_fno2d_resolution_transfer.py](../examples/audit_fno2d_resolution_transfer.py). It uses 32 training fields and 20 historical held-out fields, with zero training calls and zero physical-solver calls. Independent mesh truth, unseen-material transfer and autonomous rollout accuracy remain open.

机器可读记录见 [FNO2D 分辨率诊断](../evidence/local_studies/fno2d_resolution_transfer_20261127_r2/summary.json)，只读审计入口见 [audit_fno2d_resolution_transfer.py](../examples/audit_fno2d_resolution_transfer.py)。该审计使用 32 段训练场和 20 段历史留出场，新增训练调用为 0，物理求解器调用为 0。独立网格真值、未见材料迁移和自主滚动精度仍未闭合。
