# WP4 protected operator readout pre-screen / WP4 受保护算子读出预筛 — 2026-12-03

## English

### Purpose and scope

This deterministic sensitivity audit applies a frozen spatial-temporal readout to the saved four-family equal-weight operator mean. Inside the declared heat-rejection stage SMA region (`t10–49`, `r20–79`), the primary prediction is blended toward the saved Fourier-feature operator family mean at four fixed strengths: **0.25, 0.50, 0.75 and 1.00**. HTF and all other regions are unchanged. The audit uses the same 37 training-role conditions, 74 stage records and 50 × 101 grid already bound by the upstream OOF audit.

No model was retrained, no readout weight was fitted, no case routing was performed, no calibration or test field was read, and no physical solver was called. Because all strengths reuse the same OOF labels, this is a sensitivity result rather than independent model selection.

### Results

The unmodified four-family mean has **0.425 K** full-field RMSE, **0.439 K** SMA RMSE and **0.411 K** HTF RMSE. In the protected heat-rejection stage SMA region its RMSE is **0.402 K**. The Fourier-feature fallback is **0.255 K** in that region.

| Readout strength | Full field RMSE (K) | SMA RMSE (K) | HTF RMSE (K) | Protected heat-rejection stage SMA RMSE (K) | Change in protected RMSE | Entry error (K) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00, primary reference | 0.425 | 0.439 | 0.411 | 0.402 | — | 0 |
| 0.25 | 0.420 | 0.428 | 0.411 | 0.350 | −12.9% | 0 |
| 0.50 | 0.416 | 0.420 | 0.411 | 0.305 | −24.0% | 0 |
| 0.75 | 0.413 | 0.415 | 0.411 | 0.272 | −32.3% | 0 |
| 1.00 | **0.412** | **0.412** | 0.411 | **0.255** | **−36.6%** | 0 |

The fixed readout leaves HTF unchanged because the mask acts only on SMA. Cooling stage SMA is also unchanged. All four strengths pass the pre-screen guard fields on these reused labels: full-field RMSE stays within the 1% limit, HTF does not worsen, cooling stage SMA does not worsen, and the exact entry field remains preserved.

The largest sensitivity effect is strength **1.00**, which reduces the protected-region SMA RMSE by 36.6% relative to the four-family mean. Its protected-region RMSE is **0.219 K** for Parameter 1 and **0.391 K** for Parameter 2. The Parameter 2 value is based on six recorded conditions and remains a within-cohort diagnostic, not an unseen-parameter result.

### Decision boundary

No strength is selected or promoted. The apparent monotonic improvement is expected because the fallback is already better in the reused protected region; it does not establish that the same blend will work on independent conditions. A future readout-selection step must use a frozen calibration cohort or a newly authorized independent field cohort, with the objective and guards fixed before evaluation.

### Evidence and reproduction

- [Audit script](../examples/audit_operator_readout_prescreen.py)
- [Protocol](../evidence/local_studies/operator_readout_prescreen_20261203_r1/protocol.json), [summary](../evidence/local_studies/operator_readout_prescreen_20261203_r1/summary.json), and [verification](../evidence/local_studies/operator_readout_prescreen_20261203_r1/verification.json)
- [Protected-readout design](protocols/operator_readout_constraint_design_20261203.json)
- [Fixed operator ensemble audit](WP4_OPERATOR_OOF_ENSEMBLE_20261203.md)

New training calls: **0**. New physical-solver calls: **0**. Calibration/test fields read: **0**. Automatic model promotion: **no**.

## 中文

### 目的与范围

本次确定性敏感性审计在已保存的四算子等权均值上应用冻结的时空读出。仅在声明的放热阶段 SMA 区域（`t10–49`、`r20–79`）内，将主预测向已保存的 Fourier 特征算子集成均值进行混合，固定强度为 **0.25、0.50、0.75 和 1.00**。HTF 以及其他区域保持不变。本次使用上游 OOF 审计已经绑定的 37 个训练角色工况、74 条阶段记录和 50 × 101 网格。

本次没有重新训练模型，没有拟合读出权重，没有进行工况路由，没有读取校准集或测试集场，也没有调用物理求解器。由于所有强度都复用同一批 OOF 标签，这只是敏感性结果，不能视为独立模型选择。

### 结果

未加读出的四算子均值全场 RMSE 为 **0.425 K**，SMA RMSE 为 **0.439 K**，HTF RMSE 为 **0.411 K**。在受保护的放热阶段 SMA 区域内，其 RMSE 为 **0.402 K**；Fourier 特征算子回退预测在该区域为 **0.255 K**。

| 读出强度 | 全场 RMSE (K) | SMA RMSE (K) | HTF RMSE (K) | 受保护放热阶段 SMA RMSE (K) | 受保护区域变化 | 入口误差 (K) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00，主预测参考 | 0.425 | 0.439 | 0.411 | 0.402 | — | 0 |
| 0.25 | 0.420 | 0.428 | 0.411 | 0.350 | −12.9% | 0 |
| 0.50 | 0.416 | 0.420 | 0.411 | 0.305 | −24.0% | 0 |
| 0.75 | 0.413 | 0.415 | 0.411 | 0.272 | −32.3% | 0 |
| 1.00 | **0.412** | **0.412** | 0.411 | **0.255** | **−36.6%** | 0 |

由于读出掩膜只作用于 SMA，四个强度的 HTF 结果完全不变；冷却阶段 SMA 也保持不变。在这批复用的 OOF 标签上，四个强度都通过预筛保护项：全场 RMSE 未超过 1% 上限，HTF 没有退步，冷却阶段 SMA 没有退步，入口场仍严格保持不变。

强度 **1.00** 的敏感性效果最大，相比四算子均值使受保护区域 SMA RMSE 降低 36.6%。其中 Parameter 1 的受保护区域 RMSE 为 **0.219 K**，Parameter 2 为 **0.391 K**。Parameter 2 只有 6 个已记录工况，因此仍然只是组内诊断，不能解释为未见参数集结果。

### 决策边界

本次不选择也不晋级任何强度。结果呈现单调改善，是因为回退预测在复用的受保护区域本身已经更准确；这不能证明同一混合策略在独立工况上仍然有效。后续真正选择读出强度时，必须使用冻结的校准队列或新授权的独立场队列，并在评估前固定目标和保护条件。

### 证据与复核

- [审计脚本](../examples/audit_operator_readout_prescreen.py)
- [协议](../evidence/local_studies/operator_readout_prescreen_20261203_r1/protocol.json)、[摘要](../evidence/local_studies/operator_readout_prescreen_20261203_r1/summary.json)和[核验记录](../evidence/local_studies/operator_readout_prescreen_20261203_r1/verification.json)
- [受保护读出设计](protocols/operator_readout_constraint_design_20261203.json)
- [固定算子集成审计](WP4_OPERATOR_OOF_ENSEMBLE_20261203.md)

新增训练调用：**0**。新增物理求解器调用：**0**。读取校准/测试场：**0**。自动模型晋级：**否**。
