# WP4 operator residual localization / WP4 算子残差定位 — 2026-12-03

## English

### Scope

This read-only follow-up decomposes the verified four-family equal mean against the Fourier-feature operator family mean. It reuses the same 37 training-role conditions, six complete-case folds, 74 stage records and 50 × 101 grid. The source predictions are already saved and hash-bound by the upstream audit. No fields from calibration or test roles were read, and no fitting or physical solver call was made.

### Findings

The four-family mean reduces the pooled full-field RMSE from **0.4393 K** to **0.4255 K** and HTF RMSE from **0.4599 K** to **0.4113 K**, while SMA RMSE rises from **0.4178 K** to **0.4391 K**. The decomposition shows that this is a structured trade-off.

| Region | Change in RMSE versus Fourier-feature family mean | Interpretation |
|---|---:|---|
| HTF, cooling stage, inner radius `r00_19` | **−0.289 K (−64.1%)** | Strongest spatial gain |
| HTF, heat-rejection stage, outer radius `r80_100` | **−0.266 K (−51.9%)** | Strong outer-band gain |
| HTF, heat-rejection stage, late time `t40_49` | **−0.146 K (−39.6%)** | Late-time gain |
| HTF, cooling stage, late time `t40_49` | **−0.147 K (−48.3%)** | Late-time gain |
| SMA, heat-rejection stage, `Parameter 2` cases | **+0.193 K (+41.9%)** | Main group-level regression |
| SMA, heat-rejection stage, radial band `r40_59` | **+0.152 K (+63.8%)** | Largest radial regression |
| SMA, heat-rejection stage, radial band `r60_79` | **+0.120 K (+44.2%)** | Mid-to-outer regression |
| SMA, heat-rejection stage, late time `t40_49` | **+0.089 K (+23.3%)** | Late-time SMA regression |

The time profiles make the mechanism clearer. SMA heat-rejection stage improves during the first ten time indices (**−8.2%**) and then worsens from `t10_19` through `t30_39`, with the largest increase at `t40_49`. HTF improves after the entrance window, especially from `t20_29` onward in both stages. At cooling stage, SMA is nearly unchanged in the last time bin (**−0.2%**) even though its middle-radius bands remain worse.

The group split is also asymmetric. For Parameter 1, the four-family mean improves SMA at both stages (−1.8% and −5.4%) and HTF at both stages (−11.8% and −24.7%). For Parameter 2, heat-rejection stage SMA worsens by **41.9%**, cooling stage SMA by **5.0%**, and heat-rejection stage HTF by **6.3%**; cooling stage HTF is nearly unchanged (−0.8%). Parameter 2 has six conditions, so this is a localization result, not evidence of transfer behavior.

### Interpretation and next action

The ensemble gain is concentrated in HTF, particularly the late-time region and two radial extremes. The SMA cost is concentrated in heat-rejection stage, Parameter 2, and the middle-to-outer radial bands. This pattern supports a targeted future readout experiment that protects the SMA heat-rejection stage middle-radius residual while retaining the four-family HTF correction. It does not justify fitting a routed weight or promoting the ensemble from these reused OOF labels.

### Evidence and reproduction

- [Localization script](../examples/audit_operator_residual_localization.py)
- [Protocol](../evidence/local_studies/operator_residual_localization_20261203_r1/protocol.json), [summary](../evidence/local_studies/operator_residual_localization_20261203_r1/summary.json), [48-bin CSV](../evidence/local_studies/operator_residual_localization_20261203_r1/residual_slices.csv), and [verification](../evidence/local_studies/operator_residual_localization_20261203_r1/verification.json)
- [Upstream fixed-weight ensemble audit](WP4_OPERATOR_OOF_ENSEMBLE_20261203.md)

New training calls: **0**. New physical-solver calls: **0**. Calibration/test fields read: **0**.

## 中文

### 范围

本次只读补充分析把已核验的四算子等权均值与 Fourier 特征算子集成均值进行时间、径向和通道分解。分析复用相同的 37 个训练角色工况、六折完整工况划分、74 条阶段记录和 50 × 101 网格。来源预测已经由上游审计哈希绑定。本次未读取校准集或测试集场数组，没有重新拟合，也没有调用物理求解器。

### 结果

四算子均值将合并全场 RMSE 从 **0.4393 K** 降至 **0.4255 K**，将 HTF RMSE 从 **0.4599 K** 降至 **0.4113 K**，但 SMA RMSE 从 **0.4178 K** 增至 **0.4391 K**。分解结果表明，这是一种有明确时空结构的权衡。

| 区域 | 相对 Fourier 特征算子集成均值的 RMSE 变化 | 解释 |
|---|---:|---|
| HTF，冷却阶段，内侧 `r00_19` | **−0.289 K（−64.1%）** | 最强空间收益 |
| HTF，放热阶段，外侧 `r80_100` | **−0.266 K（−51.9%）** | 外侧带明显改善 |
| HTF，放热阶段，后段 `t40_49` | **−0.146 K（−39.6%）** | 后期收益 |
| HTF，冷却阶段，后段 `t40_49` | **−0.147 K（−48.3%）** | 后期收益 |
| SMA，放热阶段，Parameter 2 工况 | **+0.193 K（+41.9%）** | 主要分组退步 |
| SMA，放热阶段，径向带 `r40_59` | **+0.152 K（+63.8%）** | 最大径向退步 |
| SMA，放热阶段，径向带 `r60_79` | **+0.120 K（+44.2%）** | 中外侧退步 |
| SMA，放热阶段，后段 `t40_49` | **+0.089 K（+23.3%）** | 后期 SMA 退步 |

时间剖面显示了更清楚的模式。放热阶段的 SMA 在前 10 个时间点有所改善（**−8.2%**），之后从 `t10_19` 到 `t30_39` 持续退步，最大增幅出现在 `t40_49`。HTF 在入口窗口后开始改善，两个阶段从 `t20_29` 往后最明显。冷却阶段的 SMA 在最后时间段基本不变（**−0.2%**），但其中部径向带仍然较差。

分组结果同样不对称。对 Parameter 1，四算子均值在两个阶段都改善 SMA（−1.8%、−5.4%）和 HTF（−11.8%、−24.7%）。对 Parameter 2，放热阶段 SMA 退步 **41.9%**，冷却阶段 SMA 退步 **5.0%**，放热阶段 HTF 退步 **6.3%**；冷却阶段 HTF 基本不变（−0.8%）。Parameter 2 只有 6 个工况，因此这只是误差定位结果，不能作为迁移能力证据。

### 解释与下一步

集成收益主要集中在 HTF，尤其是后段时间和两个径向极端区域。SMA 代价集中在放热阶段、Parameter 2 以及中部到外部径向带。这个模式支持后续开展定向读出实验：保护放热阶段 SMA 中部径向残差，同时保留四算子均值的 HTF 修正。由于当前结果复用了相同的 OOF 标签，不能据此拟合路由权重或晋级集成模型。

### 证据与复现

- [残差定位脚本](../examples/audit_operator_residual_localization.py)
- [协议](../evidence/local_studies/operator_residual_localization_20261203_r1/protocol.json)、[摘要](../evidence/local_studies/operator_residual_localization_20261203_r1/summary.json)、[48 个分箱 CSV](../evidence/local_studies/operator_residual_localization_20261203_r1/residual_slices.csv)和[核验记录](../evidence/local_studies/operator_residual_localization_20261203_r1/verification.json)
- [上游固定权重集成审计](WP4_OPERATOR_OOF_ENSEMBLE_20261203.md)

新增训练调用：**0**。新增物理求解器调用：**0**。读取校准/测试场：**0**。
