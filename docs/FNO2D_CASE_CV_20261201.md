# FNO2D case-grouped capacity screen / FNO2D 按工况分组容量筛选

## English

### Decision

The 93,650-parameter reference configuration had the lowest error among the three FNO2D configurations on the internal case-grouped folds. It did not approach the same-fold POD/Ridge baseline. Keep FNO2D as a research branch and do not promote it as the field-model default. This screen used only the eight cases in the training archive split; it did not load the historical official test labels, run a physical solver, or establish independent generalization.

### Model and protocol

The archive supplied 32 field records from eight complete two-cycle cases, four in each reported group. Four fixed folds each held out one complete case from Parameter 1 and one from Parameter 2. Each fit used the other six cases (24 field records), and validation used the two held-out cases (8 records). Condition normalization and residual scaling were fitted on the fold’s training cases only.

All neural candidates used CPU float64, full-batch AdamW training for 150 updates, learning rate `1e-3`, weight decay `1e-5`, gradient clipping at `1.0`, and seeds `20261121`, `20261122`, and `20261123`. The reference FNO2D input has 11 condition values: nine archived controls and two stage indicators. The POD/Ridge rank-16, `alpha=1` baseline and the entry-field persistence baseline used the same folds.

| Configuration | Width | Time / space modes | Spectral blocks | Trainable parameters |
|---|---:|---:|---:|---:|
| Compact | 8 | 4 / 6 | 2 | 6,546 |
| Intermediate | 12 | 5 / 8 | 2 | 23,786 |
| Reference | 16 | 6 / 10 | 3 | 93,650 |

### Out-of-fold results

The neural values are the mean and standard deviation across three seed-specific pooled out-of-fold scores. The standard deviation describes initialization variation, not uncertainty across independently sampled cases. POD/Ridge and persistence are deterministic and are scored once over the same out-of-fold cases.

| Model | Full field RMSE (K) | SMA RMSE (K) | HTF RMSE (K) | Parameter 1 field (K) | Parameter 2 field (K) | Entry max error (K) |
|---|---:|---:|---:|---:|---:|---:|
| FNO2D compact | 4.228 ± 0.286 | 5.226 ± 0.542 | 2.889 ± 0.141 | 2.811 ± 0.305 | 5.276 ± 0.299 | 0 |
| FNO2D intermediate | 3.872 ± 0.339 | 4.757 ± 0.618 | 2.690 ± 0.136 | 2.588 ± 0.269 | 4.825 ± 0.403 | 0 |
| FNO2D reference | **3.518 ± 0.271** | **4.269 ± 0.435** | **2.548 ± 0.112** | **2.119 ± 0.293** | **4.499 ± 0.287** | 0 |
| POD/Ridge, rank 16 | **1.685** | **1.712** | **1.657** | **0.958** | **2.182** | 0 |
| Entry persistence | 4.918 | 6.155 | 3.238 | 3.530 | 5.992 | 0 |

The reference configuration ranked first within the tested FNO2D family, while both smaller configurations had higher error. POD/Ridge remained substantially more accurate on these folds. Parameter 2 also had higher error than Parameter 1 for each model family. These are findings on a small archived cohort; the group difference does not identify a causal material effect.

### Integrity, compute and limits

The run completed 36 neural fits and four fits for each of the two deterministic baselines. An independent replay pass verified all 36 neural checkpoints and all 8 baseline predictions; the maximum prediction difference was `0`, below the `1e-12` tolerance. No official test labels were loaded, no new physical simulations were run, and no default checkpoint was changed.

The pre-run estimate was 60–75 CPU minutes. Actual wall time was **116.64 minutes**, close to but below the user’s two-hour approval threshold. The estimate was low, so comparable screens should be budgeted from the measured duration rather than the earlier linear scaling estimate.

This is internal architecture selection on eight training cases, not a final test or an independent-material/grid evaluation. The historical official test cohort had been examined in earlier FNO2D work, so it cannot now serve as an untouched confirmation set. More independent compatible cases are needed before making transfer or deployment claims.

### Evidence

- [Protocol, fold assignments and model settings](../evidence/local_studies/fno2d_case_cv_20261201_r1/protocol.json)
- [Out-of-fold metrics and decision](../evidence/local_studies/fno2d_case_cv_20261201_r1/summary.json)
- [Checkpoint and baseline replay verification](../evidence/local_studies/fno2d_case_cv_20261201_r1/verification.json)
- [Training and audit entry point](../examples/fno2d_case_cv.py)

## 中文

### 结论

在三种 FNO2D 配置中，93,650 参数的参考配置在按工况分组的内部折上误差最低，但仍明显落后于同折 POD/Ridge。FNO2D 继续保留为研究分支，不晋升为默认场模型。本筛选只使用训练归档中的 8 个工况，没有读取历史正式测试标签，没有运行物理求解器，也不能证明独立泛化能力。

### 模型与协议

归档包含 8 个完整两循环工况、32 条温度场记录，Parameter 1 和 Parameter 2 各 4 个工况。四折划分每折各留出一个完整工况；每个拟合使用另外 6 个工况（24 条场记录），并在留出的 2 个工况（8 条场记录）上评价。条件归一化和残差尺度只在每折的训练工况上拟合。

所有神经候选均使用 CPU float64、全批次 AdamW，训练 150 次更新；学习率 `1e-3`、权重衰减 `1e-5`、梯度裁剪阈值 `1.0`，种子为 `20261121`、`20261122` 和 `20261123`。参考 FNO2D 的条件输入为 11 维：9 个归档控制量和 2 个阶段指示量。rank-16、`alpha=1` 的 POD/Ridge 与入口场持久化基线使用完全相同的折。

| 配置 | 宽度 | 时间 / 空间模态数 | 频谱块 | 可训练参数 |
|---|---:|---:|---:|---:|
| 紧凑 | 8 | 4 / 6 | 2 | 6,546 |
| 中等 | 12 | 5 / 8 | 2 | 23,786 |
| 参考 | 16 | 6 / 10 | 3 | 93,650 |

### 折外结果

神经模型结果为三个种子各自汇总折外预测后的均值 ± 标准差。该标准差表示初始化差异，不代表独立抽样工况带来的不确定性。POD/Ridge 和持久化基线是确定性模型，在相同折外工况上各计算一次。

| 模型 | 全场 RMSE (K) | SMA RMSE (K) | HTF RMSE (K) | Parameter 1 全场 (K) | Parameter 2 全场 (K) | 入口最大误差 (K) |
|---|---:|---:|---:|---:|---:|---:|
| FNO2D 紧凑 | 4.228 ± 0.286 | 5.226 ± 0.542 | 2.889 ± 0.141 | 2.811 ± 0.305 | 5.276 ± 0.299 | 0 |
| FNO2D 中等 | 3.872 ± 0.339 | 4.757 ± 0.618 | 2.690 ± 0.136 | 2.588 ± 0.269 | 4.825 ± 0.403 | 0 |
| FNO2D 参考 | **3.518 ± 0.271** | **4.269 ± 0.435** | **2.548 ± 0.112** | **2.119 ± 0.293** | **4.499 ± 0.287** | 0 |
| POD/Ridge，rank 16 | **1.685** | **1.712** | **1.657** | **0.958** | **2.182** | 0 |
| 入口场持久化 | 4.918 | 6.155 | 3.238 | 3.530 | 5.992 | 0 |

参考配置在所测 FNO2D 结构中排名第一，两个较小配置的误差更高；但 POD/Ridge 在这些工况折上仍明显更准确。每类模型中 Parameter 2 的误差也都高于 Parameter 1。这些结果只描述小规模归档数据，不能据组间差异认定材料因素具有因果作用。

### 完整性、计算成本与边界

本次完成 36 次神经模型拟合，以及两个确定性基线各 4 次拟合。独立回放核验通过全部 36 个神经检查点和 8 个基线预测，最大预测差值为 `0`，低于 `1e-12` 容差。未读取正式测试标签，未新增物理仿真，也未更改默认检查点。

运行前估计为 60–75 分钟 CPU；实际墙钟时间为 **116.64 分钟**，接近但未超过用户设定的两小时审批阈值。此前估计偏低，后续类似筛选应依据本次实测耗时安排预算，不再沿用原先的线性外推估计。

本结果属于 8 个训练工况上的内部结构筛选，不是最终测试，也不是独立材料或网格评价。以往 FNO2D 工作已经查看过历史正式测试工况，因此该队列不能再作为未触碰的确认集。要支持迁移或部署结论，仍需更多独立兼容工况。

### 证据

- [实验协议、折分配和模型设置](../evidence/local_studies/fno2d_case_cv_20261201_r1/protocol.json)
- [折外指标与决策](../evidence/local_studies/fno2d_case_cv_20261201_r1/summary.json)
- [检查点和基线回放核验](../evidence/local_studies/fno2d_case_cv_20261201_r1/verification.json)
- [训练与审计入口](../examples/fno2d_case_cv.py)
