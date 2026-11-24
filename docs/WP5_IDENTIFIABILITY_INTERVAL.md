# WP5 descriptive identifiability intervals / WP5 描述性可辨识区间

The interval audit [summary.json](../evidence/local_studies/wp5_identifiability_interval_20261124/summary.json) repeats the manufactured heat-equation inverse task over five fixed noise seeds, four noise levels and three observation geometries. Each fit uses the same 2-24-24-1 PINN, positive diffusivity parameterization and fixed 300-step Adam plus 25-step L-BFGS budget.

区间审计 [summary.json](../evidence/local_studies/wp5_identifiability_interval_20261124/summary.json) 在制造热方程逆问题上使用 5 个固定噪声种子、4 个噪声水平和 3 种观测几何重复拟合。每次拟合使用相同的 2-24-24-1 PINN、正扩散率参数化，以及固定 300 次 Adam 加 25 次 L-BFGS 预算。

The reported q05, q50 and q95 values are empirical spreads across the fixed repetitions. They describe optimizer and noise sensitivity for the manufactured equation. They are not statistical confidence intervals and do not establish SMA material-parameter calibration or engineering uncertainty.

报告中的 q05、q50 和 q95 是固定重复试验的经验分布范围，用于描述制造方程对优化和噪声的敏感性。它们不是统计置信区间，也不能证明 SMA 材料参数校准或工程不确定性。
