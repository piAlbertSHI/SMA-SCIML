# WP4 fixed operator ensemble audit / WP4 固定算子集成审计 — 2026-12-03

## English

### Result

This read-only audit averaged already saved six-fold, case-grouped out-of-fold predictions from the verified WP4 operator runs. It used the 37 conditions assigned to the original training role, with one complete holdout per condition and two field records per condition (stages 2 and 4). Calibration and test fields were not read. No model was retrained and no physical solver was called.

| Prediction set | Full-field RMSE (K) | SMA RMSE (K) | HTF RMSE (K) | Entry error (K) |
|---|---:|---:|---:|---:|
| Dense field MLP family mean | 0.465 | **0.547** | **0.365** | 0 |
| DeepONet family mean | 0.688 | 0.616 | 0.754 | 0 |
| Fourier-feature operator family mean | 0.439 | 0.418 | 0.460 | 0 |
| FNO2D family mean | 0.624 | 0.646 | 0.602 | 0 |
| Three-family equal mean (MLP + DeepONet + Fourier) | 0.439 | 0.462 | 0.415 | 0 |
| Four-family equal mean (+ FNO2D) | **0.425** | 0.439 | 0.411 | 0 |
| POD/Ridge deterministic reference | 1.153 | 0.839 | 1.398 | 0 |

The four-family mean lowers full-field RMSE by **3.16%** and HTF RMSE by **10.55%** relative to the Fourier-feature family mean, while SMA RMSE increases by **5.10%**. Its full-field score is lower than each individual saved family mean in this training-role OOF diagnostic. The three-family mean gives almost the same full-field score as the Fourier-feature family mean, with a larger SMA increase and a smaller HTF reduction.

The four-family mean improved the case-level full-field RMSE for 31 of 37 conditions relative to the Fourier-feature family mean. The mean case change was −0.038 K for Parameter 1 and +0.019 K for Parameter 2; Parameter 2 contains only six conditions, so this is not evidence of material transfer. The four-family mean also preserved the exact stage-entry contract: the maximum entry error was 0 K for all source families and both fixed ensemble candidates.

### What this means

The saved operators have complementary residual patterns. Adding FNO2D to the equal mean reduces the pooled field and HTF error, but its Parameter 2 weakness remains visible: the four-family mean is 0.727 K on Parameter 2 versus 0.656 K for the three-family mean and 0.666 K for the Fourier-feature family mean. The three-family mean is therefore not a clear improvement, while the four-family mean is a useful research candidate for field/HTF readout experiments.

This is an exploratory diagnostic with a known selection limitation. Before this persistent audit, a non-persisted pilot inspected convex blend weights on the same OOF labels. The fixed means therefore do not provide an independent model-selection estimate. They must not be promoted as the project default or described as test performance. A future selection study needs a frozen calibration or untouched cohort and should define the objective before fitting weights.

### Evidence and reproduction

- [Audit script](../examples/audit_operator_equal_weight_ensemble.py)
- [Protocol](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/protocol.json), [summary](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/summary.json), [case metrics](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/case_metrics.csv), and [verification](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/verification.json)
- [Verified WP4 operator comparison](WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md)
- [Verified matched FNO2D comparison](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md)

New training calls: **0**. New physical-solver calls: **0**. Calibration/test fields read: **0**.

## 中文

### 结果

本次只读审计对已核验 WP4 算子训练结果中保存的六折、按完整工况分组的折外预测进行固定权重平均。数据仅来自原始训练角色的 37 个工况，每个工况完整留出一次，每个工况包含阶段 2 和阶段 4 两条场记录。未读取校准集和测试集场数组，没有重新训练模型，也没有调用物理求解器。

| 预测集合 | 全场 RMSE (K) | SMA RMSE (K) | HTF RMSE (K) | 入口误差 (K) |
|---|---:|---:|---:|---:|
| 稠密场 MLP 集成均值 | 0.465 | **0.547** | **0.365** | 0 |
| DeepONet 集成均值 | 0.688 | 0.616 | 0.754 | 0 |
| Fourier 特征算子集成均值 | 0.439 | 0.418 | 0.460 | 0 |
| FNO2D 集成均值 | 0.624 | 0.646 | 0.602 | 0 |
| 三算子等权均值（MLP + DeepONet + Fourier） | 0.439 | 0.462 | 0.415 | 0 |
| 四算子等权均值（再加入 FNO2D） | **0.425** | 0.439 | 0.411 | 0 |
| POD/Ridge 确定性参考 | 1.153 | 0.839 | 1.398 | 0 |

相对于 Fourier 特征算子集成均值，四算子等权均值的全场 RMSE 降低 **3.16%**，HTF RMSE 降低 **10.55%**，但 SMA RMSE 增加 **5.10%**。在本次训练角色折外诊断中，它的全场分数低于每一个单独的已保存算子集成均值。三算子等权均值的全场误差几乎没有改善，SMA 增幅更大，HTF 降幅更小。

相对于 Fourier 特征算子集成均值，四算子等权均值在 37 个工况中的 31 个工况降低了全场 RMSE。Parameter 1 的平均工况变化为 −0.038 K，Parameter 2 的平均变化为 +0.019 K；Parameter 2 只有 6 个工况，因此这不能作为材料迁移证据。四算子等权均值仍保持精确入口契约：所有来源模型和两个固定集成候选的最大入口误差均为 0 K。

### 解释边界

已保存的不同算子具有互补的残差模式。加入 FNO2D 后，合并全场和 HTF 误差下降，但其 Parameter 2 弱点仍然存在：四算子均值在 Parameter 2 上为 0.727 K，三算子均值为 0.657 K，Fourier 特征算子均值为 0.666 K。因此，三算子均值不是明确的整体改进；四算子均值可以作为场和 HTF 读出实验的研究候选。

本次结果是探索性诊断，且存在已知的选择偏差。正式审计前曾使用同一批训练角色 OOF 标签做过未落盘的凸组合权重试探。因此，固定等权均值不能提供独立模型选择估计，也不能晋级为项目默认模型或表述为测试性能。后续若要选择权重，应先冻结校准集或真正未触碰的确认队列，并在拟合权重前固定优化目标。

### 证据与复现

- [审计脚本](../examples/audit_operator_equal_weight_ensemble.py)
- [协议](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/protocol.json)、[摘要](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/summary.json)、[逐工况指标](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/case_metrics.csv)和[核验记录](../evidence/local_studies/operator_equal_weight_oof_ensemble_20261203_r1/verification.json)
- [WP4 已核验算子对照](WP4_TRAINING_ROLE_OPERATOR_CV_20261202.md)
- [WP4 已核验同折 FNO2D 对照](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md)

新增训练调用：**0**。新增物理求解器调用：**0**。读取校准/测试场：**0**。
