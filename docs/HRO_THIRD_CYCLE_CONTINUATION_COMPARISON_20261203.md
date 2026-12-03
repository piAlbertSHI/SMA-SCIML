# HRO third-cycle continuation comparison / HRO 第三循环续接对照

This report replays saved historical predictions for the ordinary continuation and the selected composite checkpoint. It does not train a model, call the physical solver, or change the sealed test cohort.

本报告重放普通续接与复合检查点的历史保存预测，不训练模型、不调用物理求解器，也不改变封存测试队列。

## Result / 结果

Across the four third-cycle field rows and both channels, the arithmetic mean of the non-entry time-radius RMSE windows changes from **1.0907 K** to **1.0688 K** (-2.01%). This is a descriptive replay result; it is not a promotion decision.

四个第三循环场记录、两个通道合并后，非入口时间—径向窗口 RMSE 的算术均值从 **1.0907 K** 变为 **1.0688 K**（-2.01%）。这是描述性回放结果，不构成模型晋级决定。

| Parameter group / 参数组 | Ordinary mean non-entry window RMSE (K) | Composite mean non-entry window RMSE (K) | Change / 变化 |
|---|---:|---:|---:|
| Parameter 1 | 0.8896 | 0.8891 | -0.06% |
| Parameter 2 | 1.2918 | 1.2485 | -3.35% |

## Interpretation / 解释

- Parameter 2 carries the clear late-time SMA benefit, concentrated in the middle radial region.
- Parameter 1 has the largest localized regression in late SMA at the middle radius, with a smaller late HTF regression near the center.
- The composite checkpoint therefore remains a targeted research continuation, not a universal replacement for the protected-state reference.

- Parameter 2 的明显收益集中在 SMA 后段和中间径向区域。
- Parameter 1 最大的局部退步位于 SMA 后段中间径向区域，中心侧 HTF 后段也有较小退步。
- 因此复合检查点继续作为有针对性的研究续接方案，不替换状态保护参考作为通用默认方案。

## Evidence / 证据

The machine-readable comparison is in `summary.json` and `third_cycle_comparison.csv`. The headline metric is an arithmetic mean over non-entry time-radius windows, so the detailed table remains the authoritative spatial and temporal view. The source predictions are the three saved seeds for each run. Exact replay is checked by the companion command:

机器可读对照见 `summary.json` 和 `third_cycle_comparison.csv`。摘要指标是非入口时间—径向窗口的算术均值，详细表格仍是空间和时间差异的权威视图。源预测为两种方案各自保存的三个种子。可用以下命令执行精确回放核验：

```powershell
python -m examples.audit_hro_third_cycle_continuation --output evidence/local_studies/hro_third_cycle_continuation_20261203_r2 --verify-only
```

No physical-solver calls or fresh training calls were made. Independent material/grid coverage, energy closure and independent long-horizon truth remain open.

本轮没有物理求解器调用或新增训练。独立材料/网格覆盖、能量闭合和独立长时真值仍未完成。
