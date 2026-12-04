# WP6 Out-of-Fold Spread–Error Diagnostic — 2026-12-03

## Scope

This read-only follow-up uses the already verified four-fold WP2 training-role predictions. Each of the 29 physics-valid cases is scored by three saved seed models in its held-out fold. It evaluates two historical fitting policies: `all_train_rows` and `valid_physics_train_only`. Calibration and test cases are not read. There are no new fits, threshold selections or physical-solver calls.

## Findings

Across all 29 cases, the Spearman correlation between three-seed spread and absolute ensemble-mean residual is positive for every target under both policies. It ranges from 0.249 to 0.733 for `all_train_rows` (median 0.388) and from 0.362 to 0.794 for `valid_physics_train_only` (median 0.600). Within Parameter 1 (25 cases), correlations are positive on five of six targets for `all_train_rows` and all six for `valid_physics_train_only`; the Parameter 2 subgroup contains only four cases and is too small for a stable conclusion.

Seed spread remains much smaller than the ensemble-mean RMSE on every target, so it does not provide calibrated error magnitudes. The stronger rank association under `valid_physics_train_only` is descriptive. The two policies differ in both training-set size and label composition, so the result does not identify a causal effect of including invalid rows or establish either policy as preferable.

| Target | All rows: ρ (n=29) | Valid only: ρ (n=29) | All rows: Parameter 1 ρ (n=25) | Valid only: Parameter 1 ρ (n=25) |
|---|---:|---:|---:|---:|
| Cooling capacity, Qcool | 0.451 | 0.362 | 0.431 | 0.151 |
| Pump work, Wpump | 0.249 | 0.591 | 0.129 | 0.408 |
| COP | 0.353 | 0.614 | 0.313 | 0.425 |
| SCP (W/kg) | 0.733 | 0.794 | 0.665 | 0.695 |
| Maximum temperature span | 0.329 | 0.511 | −0.028 | 0.510 |
| Total work for COP | 0.422 | 0.609 | 0.212 | 0.424 |

Parameter 2 correlations are included in the machine-readable summary, with `n=4` for every target. They are exploratory only. The member-wise MSE identity closes to a maximum relative error of 5.86×10⁻¹⁴.

## Interpretation boundary

This result improves on the in-sample train-role comparison by using saved fold-held-out predictions. Three seed predictions still do not form posterior samples, and their spread does not identify aleatoric measurement noise. The results do not support engineering calibration or acceptance thresholds. Independent calibration data and repeated or measured outcomes remain necessary.

## Evidence

- Audit entry point: [`audit_wp6_oof_ensemble_spread.py`](../examples/audit_wp6_oof_ensemble_spread.py)
- Hash-bound [protocol](../evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/protocol.json), [summary](../evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/summary.json), and [verification](../evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/verification.json)
- Upstream WP2 OOF [summary](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/summary.json) and [verification](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/verification.json)

New training calls: **0**. New physical-solver calls: **0**. Calibration/test rows used: **0**.

---

# WP6 折外分歧—误差诊断 — 2026-12-03

## 范围

本次只读补充分析使用已核验的 WP2 四折训练角色预测。29 个物理有效工况分别由其留出折中保存的三个随机种子模型评分，并比较两种历史拟合策略：`all_train_rows` 和 `valid_physics_train_only`。不读取校准集和测试集，不新增拟合，不选择阈值，也不调用物理求解器。

## 结果

在全部 29 个工况中，两种策略下六个目标的三种子分歧与集成均值绝对残差的 Spearman 相关系数均为正。`all_train_rows` 的范围为 0.249–0.733（中位数 0.388），`valid_physics_train_only` 的范围为 0.362–0.794（中位数 0.600）。在 Parameter 1 的 25 个工况中，`all_train_rows` 有五个目标呈正相关，`valid_physics_train_only` 的六个目标均呈正相关；Parameter 2 只有 4 个工况，样本不足以支持稳定结论。

所有目标的种子分歧均明显小于集成均值 RMSE，因此其幅度没有校准。`valid_physics_train_only` 的排序相关性更强只是描述性结果。两种策略的训练样本量和标签组成同时不同，不能据此识别纳入无效记录的因果作用，也不能判定哪种策略更优。

| 目标 | 全记录：ρ（n=29） | 仅有效记录：ρ（n=29） | 全记录：Parameter 1 ρ（n=25） | 仅有效记录：Parameter 1 ρ（n=25） |
|---|---:|---:|---:|---:|
| 制冷量 Qcool | 0.451 | 0.362 | 0.431 | 0.151 |
| 泵功 Wpump | 0.249 | 0.591 | 0.129 | 0.408 |
| COP | 0.353 | 0.614 | 0.313 | 0.425 |
| SCP (W/kg) | 0.733 | 0.794 | 0.665 | 0.695 |
| 最大冷热端温差 | 0.329 | 0.511 | −0.028 | 0.510 |
| COP 总功 | 0.422 | 0.609 | 0.212 | 0.424 |

机器可读摘要保留了 Parameter 2 相关性，其每个目标均只有 `n=4`，仅作探索性记录。成员平均误差恒等式的最大相对闭合误差为 5.86×10⁻¹⁴。

## 结论边界

本结果使用保存的折外预测，相比样本内训练误差诊断更能反映留出预测。三个种子预测仍不是后验样本，其离散度也不能识别 aleatoric 测量噪声。当前结果不支持工程校准或接受阈值；仍需要独立校准数据及重复测量或实验观测。

## 证据

- 审计入口：[audit_wp6_oof_ensemble_spread.py](../examples/audit_wp6_oof_ensemble_spread.py)
- 哈希绑定的[协议](../evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/protocol.json)、[摘要](../evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/summary.json)和[核验记录](../evidence/local_studies/wp6_oof_ensemble_spread_20261203_r2/verification.json)
- 上游 WP2 折外[摘要](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/summary.json)和[核验记录](../evidence/local_studies/wp2_parameter_stratified_scalar_cv_20261201_r1/verification.json)

新增训练调用：**0**。新增物理求解器调用：**0**。使用校准/测试记录：**0**。
