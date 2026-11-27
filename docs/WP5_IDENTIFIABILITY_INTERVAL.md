# WP5 descriptive identifiability intervals / WP5 描述性可辨识区间

The interval audit [summary.json](../evidence/local_studies/wp5_identifiability_interval_20261124/summary.json) repeats the manufactured heat-equation inverse task over five fixed noise seeds, four noise levels and three observation geometries. Each fit uses the same 2-24-24-1 PINN, positive diffusivity parameterization and fixed 300-step Adam plus 25-step L-BFGS budget.

区间审计 [summary.json](../evidence/local_studies/wp5_identifiability_interval_20261124/summary.json) 在制造热方程逆问题上使用 5 个固定噪声种子、4 个噪声水平和 3 种观测几何重复拟合。每次拟合使用相同的 2-24-24-1 PINN、正扩散率参数化，以及固定 300 次 Adam 加 25 次 L-BFGS 预算。

The reported q05, q50 and q95 values are empirical spreads across the fixed repetitions. They describe optimizer and noise sensitivity for the manufactured equation. They are not statistical confidence intervals and do not establish SMA material-parameter calibration or engineering uncertainty.

报告中的 q05、q50 和 q95 是固定重复试验的经验分布范围，用于描述制造方程对优化和噪声的敏感性。它们不是统计置信区间，也不能证明 SMA 材料参数校准或工程不确定性。

## Controlled noise and observation-position sensitivity / 受控噪声与观测位置敏感性

A fixed-seed follow-up used three observation geometries and four noise levels with the same normalized noise direction. The interior grid produced the lowest dense-field RMSE, approximately **0.041–0.042**, while the near-boundary geometry reached **0.107–0.112**. The central band remained intermediate at **0.050–0.052**. The identified diffusivity stayed biased relative to the manufactured truth under the short exploratory budget, with relative errors of about **0.438–0.575** across the three geometries. Noise-level changes were smaller than the geometry effect in this screen.

一次固定种子复试使用三种观测几何和四个噪声水平，并保持相同的归一化噪声方向。内部网格的稠密场 RMSE 最低，约为 **0.041–0.042**；近边界观测为 **0.107–0.112**；中心带位于中间，为 **0.050–0.052**。短预算探索显示，识别扩散率相对制造方程真值仍有偏差，三种几何的相对误差约为 **0.438–0.575**。该筛选中，观测几何的影响大于噪声水平变化。

![WP5 inverse sensitivity](../assets/research_v1/wp5_inverse_sensitivity.png)

The machine-readable audit is [wp5_inverse_sensitivity_20261127_r1/audit.json](../evidence/local_studies/wp5_inverse_sensitivity_20261127_r1/audit.json). The result is a controlled manufactured-equation diagnostic with 12 fresh learning fits and zero physical solver calls. It informs observation design and noise testing while leaving SMA parameter calibration open.

机器可读审计见 [wp5_inverse_sensitivity_20261127_r1/audit.json](../evidence/local_studies/wp5_inverse_sensitivity_20261127_r1/audit.json)。该结果属于受控制造方程诊断，包含 12 次新增学习拟合和 0 次物理求解调用。它用于观测设计与噪声试验分析，SMA 参数校准仍然开放。
