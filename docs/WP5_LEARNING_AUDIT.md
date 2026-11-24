# WP5 learning audit / WP5 学习审计

The completed WP5 audit uses the full archived manufactured-heat-equation artifacts from the adjacent solver workspace. It evaluates the PINN and data-only checkpoints on 2,438 interior points that are excluded from the sparse observations. The audit makes no new physical simulation call and does not infer SMA material properties.

已完成的 WP5 审计使用相邻求解器工作区中的完整制造热方程归档产物。在 2,438 个未出现在稀疏观测中的内部点上评价 PINN 和 data-only 检查点。审计没有调用新的物理仿真，也不推断 SMA 材料性质。

The three PINN runs have unseen-interior RMSE **0.000128–0.000668** and common-coefficient PDE residual RMS **0.00344–0.01044**. The data-only controls have unseen-interior RMSE **0.0133–0.0176** and common-coefficient residual RMS **0.354–0.512**.

三个 PINN 运行的未观测内部 RMSE 为 **0.000128–0.000668**，统一系数下的 PDE 残差 RMS 为 **0.00344–0.01044**。data-only 对照的未观测内部 RMSE 为 **0.0133–0.0176**，统一系数下的残差 RMS 为 **0.354–0.512**。

The result validates the manufactured inverse-PDE learning procedure. It does not validate SMA material calibration. The controlled study now includes a descriptive repeated-seed identifiability interval audit, while full SMA parameter calibration and held-tail stability remain open.

该结果验证了制造逆 PDE 学习流程，但不验证 SMA 材料标定。受控研究现已包含重复种子的描述性可辨识区间审计，完整 SMA 参数标定和尾段稳定性仍未完成。

Machine-readable evidence is stored in [audit.json](../evidence/local_studies/wp5_learning_audit_20261124/audit.json).

## Controlled sensitivity follow-up / 受控敏感性复试

A fixed-seed follow-up separates observation noise from observation geometry on the same manufactured equation. It uses one initialization, one normalized noise direction, four noise levels and three position schemes. Twelve fits complete in 23.4 seconds with no solver calls.

一次固定种子的复试在同一制造方程上分离观测噪声和观测几何。实验固定一个初始化、一个归一化噪声方向、4 个噪声水平和 3 种位置方案。12 次拟合用时 23.4 秒，没有调用求解器。

| Observation scheme / 观测方案 | Sensitivity norm / 敏感度范数 | Dense RMSE at noise 0.03 / 噪声 0.03 场 RMSE | Relative parameter error / 参数相对误差 |
|---|---:|---:|---:|
| Interior grid / 内部网格 | 7.149 | 0.0023 K | 0.10% |
| Central band / 中心带 | 7.168 | 0.0077 K | 3.57% |
| Near boundary / 近边界 | 3.267 | 0.0082 K | 3.78% |

The manufactured study shows that position geometry changes parameter sensitivity under matched optimization. It supplies a reproducible method audit. It does not close the SMA-specific noise, sensor-placement or material-identifiability boundary.

制造方程结果表明，在优化条件一致时，观测位置会改变参数敏感度。该结果补齐了可复现的方法审计，但仍未闭合 SMA 专属噪声、传感器布置和材料可辨识性边界。

The controlled records are stored in [summary.json](../evidence/local_studies/wp5_inverse_sensitivity_20261124/summary.json), and the protocol is executable with:

```bash
python -m examples.wp5_inverse_sensitivity \
  --output evidence/local_studies/wp5_inverse_sensitivity_20261124
```

## Repeated-seed descriptive intervals / 重复种子描述性区间

The follow-up interval study repeats the manufactured fit for five fixed noise seeds at each of three observation geometries and four noise levels. It produces empirical q05/q50/q95 spreads for the fitted diffusivity, relative parameter error and dense-field RMSE. The interior grid has the narrowest parameter spread at low and moderate noise, while near-boundary observations show a wider spread. These are optimizer-and-noise envelopes, not statistical confidence intervals or SMA identifiability results.

后续区间研究在 3 种观测几何和 4 个噪声水平下使用 5 个固定噪声种子重复制造方程拟合，输出拟合扩散率、参数相对误差和稠密场 RMSE 的 q05/q50/q95 范围。低到中等噪声下，内部网格的参数范围最窄，近边界观测的范围更宽。这些结果是优化器与噪声经验包络，不是统计置信区间，也不是 SMA 可辨识性结论。

The 60-fit interval evidence is [summary.json](../evidence/local_studies/wp5_identifiability_interval_20261124/summary.json), with the method boundary documented in [WP5_IDENTIFIABILITY_INTERVAL.md](WP5_IDENTIFIABILITY_INTERVAL.md).
