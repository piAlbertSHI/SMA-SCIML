# WP2 masked regression and source-status multitask screen / WP2 掩码回归与来源状态多任务筛选

## Scope / 范围

This learning-only screen tested whether non-valid training rows could inform a separate source-status head without supplying regression targets. It used only the original 37-case training role from the 63-case archive: 29 physics-valid cases for performance regression and 8 reconciled non-valid source statuses. The latter combine physics-gate failures, execution-domain failures and completed non-exportable records; they are not an independently observed physical-failure endpoint.

本轮纯学习筛选检验：非有效训练记录能否用于单独的来源状态分类头，同时不向性能回归提供目标值。数据仅来自 63 例归档的原始 37 例训练角色：29 个物理有效工况用于性能回归，另有 8 个经对账的非有效来源状态。后者混合了物理门失败、执行域失败和已完成但不可导出的记录，不是独立观测的物理失效标签。

The historical 29-valid-case four-fold map was preserved. The eight non-valid rows were assigned once each, two per fold, so every train-role case was held out for the source-status task. Calibration and test roles remained closed. The regression scores therefore cover 29 valid OOF cases, while status scores cover 37 OOF cases. Group labels use **Parameter 1** and **Parameter 2**; this archive contains no third parameter group.

本轮沿用历史 29 个有效工况的四折映射。8 条非有效记录各自仅进入一个留出折，每折 2 条，因此全部训练角色均对来源状态任务进行了 OOF 评价。calibration 和 test 角色保持封存。回归分数覆盖 29 个有效 OOF 工况，状态分数覆盖全部 37 个 OOF 工况。参数组统一称为 **Parameter 1** 和 **Parameter 2**；当前归档没有第三个参数组。

## Model and comparison / 模型与对照

Each neural branch used a shared MLP trunk **7 → 32 → 32** with SiLU activations, followed by a six-output scalar head and a separate one-logit source-status head. The six regression outputs comprise the five formal WP2 targets plus auxiliary total COP work. Each fit used three network members, 300 full-batch epochs, AdamW at learning rate 0.002 with weight decay 0.0001, gradient-norm clipping at 10 and float64 CPU arithmetic. Three paired seeds were run in each of four folds.

每个神经分支使用共享 MLP 主干 **7 → 32 → 32** 和 SiLU 激活，之后接六输出标量头及一个独立来源状态 logit 头。六个回归输出包括 WP2 五个正式目标和辅助 COP 总功。每次拟合训练 3 个网络成员，使用 300 轮全批量训练、学习率 0.002 且权重衰减 0.0001 的 AdamW、梯度范数裁剪 10，并以 float64 在 CPU 上计算。每个四折分区使用三个配对种子。

The five policies were: regression on all rows; valid-only regression; a masked-regression control whose input scaler also sees all permitted training rows; and masked regression plus an unweighted binary source-status loss at λ=0.1 or 0.5. Invalid rows never contributed to either masked model's regression loss or target scaler. The control isolates the effect of sharing the trunk with the status task. A fold-local, class-balanced Logistic model and fold-local training prevalence provided status baselines.

五种策略分别为：所有记录参与回归；仅有效记录参与回归；掩码回归控制组（输入标准化器也使用该折允许的全部训练记录）；以及掩码回归加来源状态二元损失，权重 λ 为 0.1 或 0.5。非有效记录从两个掩码策略的回归损失和目标标准化中完全排除。控制组用于区分输入标准化变化和共享来源状态任务的影响。另以折内类别平衡 Logistic 模型和折内训练比例作为状态基线。

## Regression results / 回归结果

The table gives mean RMSE ± sample standard deviation across the three seeds, evaluated on the same 29 valid OOF cases. Pump-work values are in units of $10^{-4}$ J. Seed spread is descriptive and is not a confidence interval across designs.

下表为三个种子在相同 29 个有效 OOF 工况上的 RMSE 均值 ± 样本标准差。泵功数值单位为 $10^{-4}$ J。种子间离散度仅作描述，不是工况总体置信区间。

| Policy / 策略 | $Q_{cool}$ (J) | $W_{pump}$ ($10^{-4}$ J) | COP | SCP (W/kg) | Maximum temperature span (K) / 最大温差 |
|---|---:|---:|---:|---:|---:|
| All-row regression / 全记录回归 | 0.560 ± 0.147 | 1.51 ± 0.20 | 0.0616 ± 0.0052 | 33.21 ± 4.18 | 0.0801 ± 0.0140 |
| Valid-only regression / 仅有效记录回归 | 0.619 ± 0.105 | 1.91 ± 0.21 | 0.1053 ± 0.0081 | 45.86 ± 2.99 | 0.0816 ± 0.0193 |
| Masked-regression control / 掩码回归控制组 | 0.600 ± 0.079 | 2.05 ± 0.24 | 0.1030 ± 0.0040 | 55.88 ± 3.65 | 0.0804 ± 0.0175 |
| Masked multitask, λ=0.1 / 掩码多任务，λ=0.1 | 0.684 ± 0.103 | 2.04 ± 0.21 | 0.0869 ± 0.0063 | 45.43 ± 7.83 | 0.0867 ± 0.0253 |
| Masked multitask, λ=0.5 / 掩码多任务，λ=0.5 | 0.841 ± 0.139 | 1.86 ± 0.24 | 0.0986 ± 0.0181 | 39.48 ± 9.80 | 0.1033 ± 0.0286 |

No single masked-multitask strength improved all formal targets against the masked-regression control, and the two parameter groups showed different COP responses. For example, λ=0.1 changed COP RMSE from 0.0607 to 0.0671 for Parameter 1 ($n=25$), and from 0.2319 to 0.1609 for Parameter 2 ($n=4$). At λ=0.5 the corresponding values were 0.0901 and 0.1297. The four-case Parameter 2 result is descriptive only; neither branch is promoted.

没有一种掩码多任务强度能在所有正式目标上优于掩码回归控制组，两个参数组的 COP 响应也不同。例如，λ=0.1 时，Parameter 1（$n=25$）COP RMSE 从 0.0607 变为 0.0671，Parameter 2（$n=4$）则从 0.2319 变为 0.1609。λ=0.5 时对应数值为 0.0901 和 0.1297。Parameter 2 只有 4 例，结果仅作描述；两个分支均不晋升。

## Source-status results / 来源状态结果

| OOF classifier / OOF 分类器 | Average precision / 平均精确率 | ROC-AUC | Brier | Balanced accuracy at 0.5 / 阈值 0.5 平衡准确率 |
|---|---:|---:|---:|---:|
| Masked multitask, λ=0.1 / 掩码多任务，λ=0.1 | 0.358 ± 0.011 | 0.751 | 0.214 | 0.480 |
| Masked multitask, λ=0.5 / 掩码多任务，λ=0.5 | 0.317 ± 0.015 | 0.678 | 0.275 | 0.442 |
| Class-balanced Logistic / 类别平衡 Logistic | 0.404 | 0.793 | 0.168 | 0.754 |
| Fold prevalence / 折内训练比例 | 0.212 | 0.487 | 0.170 | 0.500 |

Both shared-trunk classifiers underperformed the independent Logistic baseline on ranking and Brier score. At a 0.5 threshold applied to the mean OOF probabilities, λ=0.1 identified 1 of 8 non-valid rows while flagging 6 of 29 valid rows; λ=0.5 identified 1 of 8 and flagged 7 of 29. The balanced Logistic baseline identified 6 of 8 while flagging 7 of 29. These counts are small-cohort diagnostics, not a selected operating threshold or a calibrated acceptance rule.

两个共享主干分类器的排序和 Brier 分数均低于独立 Logistic 基线。对 OOF 概率种子均值应用 0.5 阈值时，λ=0.1 识别出 8 条非有效记录中的 1 条，同时将 29 条有效记录中的 6 条标为风险；λ=0.5 识别出 1/8，同时标记 7/29。类别平衡 Logistic 基线识别出 6/8，同时标记 7/29。由于样本量很小，这些数量只作诊断，不构成选定运行阈值或校准接受规则。

The auxiliary task therefore did not improve the present regression baseline and did not outperform the separate status model. The evidence supports keeping scalar regression and source-status screening separate for this archive. It does not establish physical failure prediction, material generalization or reliable acceptance of new designs.

因此，当前辅助任务没有改善回归基线，也没有超过独立状态模型。对当前归档，更合适的做法是将标量回归与来源状态筛查分开。该结果不能证明物理失效预测、材料泛化或新设计接受可靠性。

## Verification and evidence / 核验与证据

The screen completed **60 fits / 180 networks** in 85.3 CPU seconds. A separate verification process replayed all **60** saved checkpoints exactly, recomputed the regression and status metrics, verified that masked regression used no non-valid target, and confirmed that calibration/test rows were unused. Physical-solver calls: **0**.

本轮共完成 **60 次拟合 / 180 个网络**，CPU 用时 85.3 秒。独立核验进程精确回放了全部 **60 个**检查点，重新计算回归和状态指标，确认掩码回归没有使用非有效目标，并核实 calibration/test 记录均未使用。物理求解器调用：**0**。

- [Protocol / 协议](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/protocol.json)
- [Summary / 摘要](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/summary.json)
- [Verification / 核验](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/verification.json)
- [Regression OOF predictions / 回归 OOF 预测](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/regression_oof.csv)
- [Source-status OOF predictions / 来源状态 OOF 预测](../evidence/local_studies/wp2_failure_aware_multitask_20261202_r1/source_status_oof.csv)
- [Training entry point / 训练入口](../examples/wp2_failure_aware_multitask_screen.py)
