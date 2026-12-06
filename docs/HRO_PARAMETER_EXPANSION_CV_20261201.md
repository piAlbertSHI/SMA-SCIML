# HRO Parameter-Group Expansion: Cross-Validation Audit

## English

### Decision

The archived-data expansion experiment is complete, but the adapter does **not** pass the registered promotion gate. Keep the current HRO model unchanged. No final candidate was fitted, and the reserved three-cycle cases were not opened.

All user-facing group names in this study are **Parameter 1** and **Parameter 2**. These are labels for the two archived condition groups, not claims that the model supports a third group or interpolates between groups. The continuous geometry and operating controls remain model inputs.

### Model and protocol

The experiment trained only a zero-initialized, time-gated residual readout for the cycle-2, cooling stage heat-transfer-fluid (HTF) temperature field. The state backbone and other readouts were frozen. Each leave-one-condition-out fold used four conditions for fitting and one held-out condition, with three fixed seeds and 120 AdamW updates per fit (learning rate `3e-4`, weight decay `1e-4`, gradient clipping at `1.0`). This produced 30 trained branches across the two groups. All data came from the existing archive; no physical solver was run.

The archived cohort contains ten compatible two-cycle conditions, five per group, plus two reserved three-cycle conditions, one per group. The archive manifest and source request sidecars were checked, and the physics fingerprint and state/field contracts match the current HRO. The raw MAT files named by the legacy index were unavailable locally, so their original file hashes could not be independently rechecked.

### Held-out results

| Group | Late-stage HTF RMSE change | Full-forecast HTF RMSE change | Condition folds improved | Seed-stable folds | Gate |
|---|---:|---:|---:|---:|---|
| Parameter 1 | −2.73% | −1.49% | 3/5 | 3/5 | Fail |
| Parameter 2 | −23.15% | −6.14% | 4/5 | 4/5 | Pass |

Changes compare the candidate with the joint-reference model; negative values indicate lower RMSE. Fold results pool the three seed RMSE values within each held-out condition. SMA, states, cooling stage entry HTF, both heat-rejection stage HTF fields, and cycle-1 cooling stage HTF were exactly unchanged in the routed composition (maximum absolute difference `0`). The pooled future full-field RMSE changed by −0.45% for Parameter 1 and −3.13% for Parameter 2.

The overall gate requires both groups to pass, so the adapter is **not promoted**. Parameter 1 misses the minimum of four improved condition folds and the four-fold seed-stability requirement. The aggregate improvement hides substantial condition-specific regressions:

- Parameter 1, held-out fold 4: late HTF RMSE +81.9%; full-forecast HTF RMSE +9.3%.
- Parameter 2, held-out fold 1: late HTF RMSE +116.3%; full-forecast HTF RMSE +31.2%.

These failures occur at sparse regions of the archived control range. Parameter 1 fold 4 is the smallest radius/thickness condition in its group (`32 mm`, `0.16 mm`). Parameter 2 fold 1 has the largest flush-volume target ratio in its group (`1.171`). This is consistent with weak local coverage, but five cases per group are insufficient to establish the cause.

![Condition-level HTF cross-validation results](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/figures/parameter_group_condition_cv.png)

### Audit correction and limits

The initial training summary counted each seed row as a separate fold. The replay audit corrected this by pooling the three seeds within each held-out condition, giving five condition folds per group. It replayed all 30 saved adapters and verified the zero-initialized source replay and protected outputs. The original run artifacts remain preserved; use the corrected audit summary for condition-level gate counts.

The two three-cycle conditions remain unopened because the cross-validation gate failed. This experiment does not establish material transfer, a third Parameter group, interpolation, or generalization beyond the archived ranges. The current archive audit found no additional compatible two-cycle cases to add. A new candidate should wait for additional independent conditions or a genuinely separate evaluation set; tuning against these same folds would make them development data.

### Local evidence

- Corrected replay audit: [`summary.json`](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/summary.json)
- Corrected protocol: [`protocol.json`](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/protocol.json)
- Original training branch summary and protocol: [summary](../evidence/local_studies/hro_parameter_expansion_cv_20261130_r2/summary.json) · [protocol](../evidence/local_studies/hro_parameter_expansion_cv_20261130_r2/protocol.json)
- Preserved first-fold run protocol: [protocol](../evidence/local_studies/hro_parameter_expansion_cv_20261130_r1/protocol.json)
- Archived cohort contract audit: [`audit.json`](../evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/audit.json)

No GitHub update was made.

## 中文

### 结论

本轮已完成归档数据扩充实验，但参数适配器**未通过预设晋级门槛**，因此保留当前 HRO 模型，不拟合最终候选，也不打开预留的三循环工况。

本报告统一使用 **Parameter 1** 和 **Parameter 2**，表示归档中的两个工况组。这只是分组标签，不能据此声称模型支持第三组或能够在组间插值。连续的几何与运行参数仍作为模型输入。

### 模型与协议

本轮只训练了一个零初始化、带时间门控的残差读出头，用于预测第二循环冷却阶段的传热流体（HTF）温度场。状态骨干和其他读出头保持冻结。每个留一工况折用 4 个工况训练、1 个工况验证，使用 3 个固定随机种子，每次训练 120 步；优化器为 AdamW，学习率 `3e-4`、权重衰减 `1e-4`、梯度裁剪阈值 `1.0`。两组共训练 30 个分支。全部使用现有归档数据，没有调用物理求解器。

兼容归档包含 10 个两循环工况，每组 5 个；另有 2 个三循环工况，每组 1 个，保留作独立描述性检查。归档清单、源请求旁文件均已核对；物理指纹以及状态和温度场契约与当前 HRO 一致。旧索引所列的原始 MAT 文件在本地不可用，因此无法重新核验这些 MAT 文件的原始哈希。

### 留出结果

| 参数组 | 后段 HTF RMSE 变化 | 全预测段 HTF RMSE 变化 | 改善的工况折 | 种子稳定折 | 门槛 |
|---|---:|---:|---:|---:|---|
| Parameter 1 | −2.73% | −1.49% | 3/5 | 3/5 | 未通过 |
| Parameter 2 | −23.15% | −6.14% | 4/5 | 4/5 | 通过 |

变化量是候选相对联合参考模型的差值，负数表示 RMSE 降低。每个留出工况先汇总 3 个种子的 RMSE，再计为一个工况折。拼接输出中的 SMA、状态、冷却阶段入口 HTF、两个放热阶段 HTF 场以及第一循环冷却阶段 HTF 均保持精确不变，最大绝对差为 `0`。完整未来场 RMSE 在 Parameter 1 下降 `0.45%`，在 Parameter 2 下降 `3.13%`。

整体门槛要求两组都通过，因此本适配器**不晋级**。Parameter 1 未达到至少 4/5 个工况折改善以及至少 4/5 折种子稳定的要求。平均值掩盖了明显的单工况退步：

- Parameter 1 第 4 折：后段 HTF RMSE 增加 `81.9%`，全预测段 HTF RMSE 增加 `9.3%`。
- Parameter 2 第 1 折：后段 HTF RMSE 增加 `116.3%`，全预测段 HTF RMSE 增加 `31.2%`。

退步工况位于归档控制范围覆盖较稀疏的位置。Parameter 1 第 4 折是该组半径和壁厚最小的工况（`32 mm`、`0.16 mm`）；Parameter 2 第 1 折的目标冲洗体积比为该组最大值（`1.171`）。这与局部样本覆盖不足相符，但每组只有 5 个工况，尚不足以确认成因。

![按工况折汇总的 HTF 交叉验证结果](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/figures/parameter_group_condition_cv.png)

### 审计修正与结论边界

初始训练汇总曾把每个种子记录误当作独立工况折。重放审计已按留出工况汇总三个种子，因此每组只有 5 个工况折。审计重放了全部 30 个已保存适配器，并核验零初始化模型回放及受保护输出。原始训练记录均予保留；工况折门槛请以修正后的审计汇总为准。

由于交叉验证门槛未通过，两个三循环工况仍未打开。本实验不能证明材料迁移、第三个 Parameter 组、组间插值或超出归档范围的泛化。当前已核对的多循环归档没有其他可兼容加入的两循环工况。应先取得更多独立工况或独立评估集，再开发新的候选；若继续针对本轮相同折调参，这些工况就会转为开发数据。

### 本地证据

- 修正后的重放审计：[`summary.json`](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/summary.json)
- 修正后的协议：[`protocol.json`](../evidence/local_studies/hro_parameter_expansion_cv_audit_20261201_r1/protocol.json)
- 原始训练分支汇总与协议：[汇总](../evidence/local_studies/hro_parameter_expansion_cv_20261130_r2/summary.json) · [协议](../evidence/local_studies/hro_parameter_expansion_cv_20261130_r2/protocol.json)
- 首次运行协议：[协议](../evidence/local_studies/hro_parameter_expansion_cv_20261130_r1/protocol.json)
- 归档数据契约审计：[`audit.json`](../evidence/local_studies/hro_archived_multicycle_expansion_20261130_r1/audit.json)

本轮未更新 GitHub。
