# WP6 Ensemble Spread and Residual Audit — 2026-12-03

## Scope and result

This read-only audit compares the saved five-member scalar ensemble's between-member spread with its archived prediction residuals. It uses only the 54 cases reconciled as physics-valid: 29 train, 13 calibration and 12 test cases. The nine invalid records are excluded. No model was fitted, no threshold was selected, and no physical solver was called.

Across the six targets, test-set Spearman correlations between ensemble spread and absolute ensemble-mean residual are positive but modest, ranging from 0.147 to 0.573 (median 0.308, 12 valid cases per target). The relationship varies by target. On five of six targets, the test-set root-mean-square ensemble spread is below the ensemble-mean RMSE; pump work is the exception. These results show descriptive ranking association, not calibrated uncertainty or an acceptance rule.

## Held-out diagnostics

| Target | Calibration RMSE | Calibration RMS spread | Calibration Spearman ρ | Test RMSE | Test RMS spread | Test Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| Cooling capacity, Qcool (J) | 0.5301 | 0.2343 | 0.247 | 0.2379 | 0.2271 | 0.287 |
| Pump work, Wpump (J) | 3.8×10⁻⁵ | 5.7×10⁻⁵ | 0.407 | 3.6×10⁻⁵ | 3.9×10⁻⁵ | 0.329 |
| COP | 0.0326 | 0.0225 | 0.258 | 0.0272 | 0.0234 | 0.147 |
| SCP (W/kg) | 17.2641 | 6.1006 | 0.495 | 11.9418 | 6.0143 | 0.462 |
| Maximum temperature span (K) | 0.0379 | 0.0352 | 0.137 | 0.0337 | 0.0190 | 0.573 |
| Total work for COP (J) | 0.1446 | 0.0994 | 0.462 | 0.1377 | 0.1134 | 0.273 |

Calibration and test correlations are descriptive, based on 13 and 12 valid cases respectively. The training-role values are in-sample and are reported only in the machine-readable summary.

## What the decomposition means

For each archived case and target, the mean squared error averaged over the five saved members satisfies

$$
\frac{1}{M}\sum_{m=1}^{M}(\hat y_m-y)^2
=\operatorname{Var}_{m}(\hat y_m)+(\bar{\hat y}-y)^2,
\qquad M=5.
$$

The maximum relative closure error is 3.11×10⁻¹⁴. This identity separates member-to-member variation from the squared residual of the ensemble mean. It does not identify aleatoric measurement noise: each case has one deterministic archived outcome, and the five trained members are not posterior samples. The 12-case valid test group is too small to support engineering calibration or reliable acceptance thresholds.

## Reproducibility and evidence

- Audit entry point: [`audit_wp6_aleatoric_decomposition.py`](../examples/audit_wp6_aleatoric_decomposition.py)
- [Protocol](../evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2/protocol.json), [summary](../evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2/summary.json), and [hash-bound verification](../evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2/verification.json)
- Validity labels and exclusions: [`WP2 failure-label reconciliation`](../evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json)
- Existing WP6 readiness boundary: [`WP6 evidence-readiness report`](WP6_EVIDENCE_READINESS_20261203.md)

Fresh training calls: **0**. Fresh physical-solver calls: **0**. Engineering acceptance: **not enabled**.

---

# WP6 集成分歧与残差审计 — 2026-12-03

## 范围与结果

本次只读审计比较已保存的五成员标量集成模型的成员间分歧与预测残差。仅纳入标签对账确认的 54 个物理有效工况：训练集 29 个、校准集 13 个、测试集 12 个；排除 9 个无效记录。没有重新训练模型、选择阈值或调用物理求解器。

六个目标的测试集 Spearman 相关系数均为正，但幅度有限，成员分歧与集成均值绝对残差的相关系数介于 0.147–0.573，中位数为 0.308（每个目标 12 个有效测试工况）。这种关系随目标而变化。六个目标中有五个的测试集集成分歧均方根低于集成均值 RMSE，泵功是唯一例外。结果只能说明当前样本中的描述性排序关系，不构成校准不确定度或工程接受规则。

## 留出集诊断

| 目标 | 校准 RMSE | 校准 RMS 分歧 | 校准 Spearman ρ | 测试 RMSE | 测试 RMS 分歧 | 测试 Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| 制冷量 Qcool (J) | 0.5301 | 0.2343 | 0.247 | 0.2379 | 0.2271 | 0.287 |
| 泵功 Wpump (J) | 3.8×10⁻⁵ | 5.7×10⁻⁵ | 0.407 | 3.6×10⁻⁵ | 3.9×10⁻⁵ | 0.329 |
| COP | 0.0326 | 0.0225 | 0.258 | 0.0272 | 0.0234 | 0.147 |
| SCP (W/kg) | 17.2641 | 6.1006 | 0.495 | 11.9418 | 6.0143 | 0.462 |
| 最大冷热端温差 (K) | 0.0379 | 0.0352 | 0.137 | 0.0337 | 0.0190 | 0.573 |
| COP 总功 (J) | 0.1446 | 0.0994 | 0.462 | 0.1377 | 0.1134 | 0.273 |

校准集和测试集相关系数分别基于 13 和 12 个有效工况，只作描述。训练集结果属于样本内诊断，仅保存在机器可读摘要中。

## 分解的含义

对每个已归档工况和目标，五个成员预测的平均平方误差满足

$$
\frac{1}{M}\sum_{m=1}^{M}(\hat y_m-y)^2
=\operatorname{Var}_{m}(\hat y_m)+(\bar{\hat y}-y)^2,
\qquad M=5.
$$

该恒等式的最大相对闭合误差为 3.11×10⁻¹⁴。它将成员间变化与集成均值残差平方分开，但不能识别 aleatoric 测量噪声：每个工况只有一个确定性的归档结果，而且五个已训练成员并非后验样本。有效测试集仅 12 例，不能据此建立工程校准或可靠的接受阈值。

## 复现与证据

- 审计入口：[audit_wp6_aleatoric_decomposition.py](../examples/audit_wp6_aleatoric_decomposition.py)
- [协议](../evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2/protocol.json)、[摘要](../evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2/summary.json)和[哈希核验](../evidence/local_studies/wp6_aleatoric_decomposition_20261203_r2/verification.json)
- 有效性标签及排除依据：[WP2 失败标签对账](../evidence/local_studies/wp2_scalar_failure_reconciliation_20261125/audit.json)
- 现有 WP6 边界：[WP6 证据就绪度报告](WP6_EVIDENCE_READINESS_20261203.md)

新增训练调用：**0**。新增物理求解器调用：**0**。工程接受能力：**未启用**。
