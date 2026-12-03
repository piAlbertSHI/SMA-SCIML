# WP4 operator comparison on the training role / WP4 训练角色内算子对照

## English

### Result

Four field predictors were compared by six-fold, case-grouped out-of-fold (OOF) evaluation using only the 37 conditions assigned to the original training role. The Fourier-feature operator had the lowest pooled full-field RMSE at **0.457 ± 0.011 K**; the dense field MLP was close at **0.478 ± 0.008 K** and had the lowest HTF error. The MLP led on the six **Parameter 2** cases, while the Fourier-feature operator led on **Parameter 1** and on SMA overall. The deterministic POD/Ridge baseline scored **1.153 K**.

| Model | Architecture | Trainable parameters | Full field RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---|---:|---:|---:|---:|
| POD/Ridge | Training-fold POD, rank 16; Ridge coefficient regression, α = 1 | — | 1.153 | 0.839 | 1.398 |
| Dense field MLP | 220 → 128 → 128 → 10,100; GELU; fixed-grid residual output | 1,347,700 | 0.478 ± 0.008 | 0.564 ± 0.012 | **0.375 ± 0.004** |
| DeepONet | Branch 220 → 128 → 128 → 128; coordinate trunk 3 → 128 → 128 → 64 | 86,592 | 0.708 ± 0.050 | 0.632 ± 0.035 | 0.776 ± 0.062 |
| Fourier-feature operator | Same branch; 23-feature Fourier coordinate trunk 23 → 128 → 128 → 64 | 89,152 | **0.457 ± 0.011** | **0.442 ± 0.026** | 0.472 ± 0.012 |

Neural results are mean ± sample standard deviation across three initializations after pooling each seed's OOF predictions. This spread is not a confidence interval over conditions. POD/Ridge is deterministic and is reported once.

| Report-facing group | POD/Ridge | Dense field MLP | DeepONet | Fourier-feature operator |
|---|---:|---:|---:|---:|
| Parameter 1 field RMSE (K) | 1.068 | 0.432 ± 0.011 | 0.643 ± 0.047 | **0.397 ± 0.009** |
| Parameter 2 field RMSE (K) | 1.517 | **0.669 ± 0.002** | 0.976 ± 0.064 | 0.689 ± 0.026 |

Each fold held out one complete case from Parameter 2 and five or six complete cases from Parameter 1. The six Parameter 2 cases therefore contribute one case apiece to the OOF score; this is a small, within-group comparison and does not test transfer to an unseen parameter set. The exact-entry maximum error was **0 K** for every model.

### Data and model contract

The source archive contains 63 one-cycle conditions with fixed 50 × 101 field grids. Its frozen roles are 37 training, 13 calibration and 13 test conditions. This study accessed field arrays only for the 37 training conditions. The calibration and test field arrays were not read, and their roles were not changed. The training cohort contains 31 Parameter 1 and six Parameter 2 conditions, yielding 74 stage records across stages 2 and 4.

Every model receives 220 inputs: 202 observed entry-profile values from the two fields, two stage indicators, two parameter-group indicators, six geometry/operating controls, and eight causal side-state values. It predicts a two-channel residual field on the 50 × 101 grid. A shared time gate makes the predicted entry profile exactly equal to the observed entry profile.

POD bases, input scaling and residual scales were fitted using each fold's training cases only. Each neural architecture used CPU float64, full-batch AdamW, learning rate 1 × 10⁻³, weight decay 1 × 10⁻⁵, gradient clipping at 1, 150 updates per fit and three fixed seeds. This gives 54 neural fits plus six POD/Ridge fits. The run completed in **21.1 minutes**. No physical solver was called.

### Interpretation and limits

The Fourier-feature operator gave the best pooled field and SMA scores, while the larger MLP gave the best HTF score and a slightly lower Parameter 2 error. DeepONet remained above the other neural candidates in this screen. These results support retaining the Fourier-feature operator and MLP as complementary WP4 candidates; they do not justify replacing a project default. The training-role cross-validation uses a small, selected existing-data cohort, and both parameter groups remain represented in every fold. It does not establish material transfer, independent generalization, long-horizon rollout skill, mesh transfer or energy closure.

The archive contains two report-facing parameter groups. Its geometry and operating controls vary continuously and are already explicit model inputs. There is no third independent parameter group in this archive; adding one requires a separately sourced dataset or a newly authorized simulation budget.

The Fourier-feature operator in this comparison is a branch–trunk model with Fourier coordinate embeddings. It is distinct from the spectral FNO2D model. The matched FNO2D comparison has since been completed on the same six folds: 18 fits at 150 updates took **139.3 CPU minutes**, with no calibration or test fields read and no physical solver calls. FNO2D achieved **0.684 ± 0.077 K** full-field RMSE, below DeepONet (**0.708 ± 0.050 K**) but above the Fourier-feature operator (**0.457 ± 0.011 K**) and dense field MLP (**0.478 ± 0.008 K**). It remains a research candidate and is not promoted as the default. See the [matched FNO2D comparison](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md) for the full metrics and replay evidence.

### Evidence and reproduction

- [Frozen protocol and six fold assignments](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/protocol.json)
- [OOF metrics and model summary](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/summary.json)
- [Independent checkpoint replay audit](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/verification.json)
- [Training and verify-only runner](../examples/operator_training_cohort_case_cv.py)

Run preflight, training, and an independent replay pass from the repository root:

```powershell
python -m examples.operator_training_cohort_case_cv --preflight
python -m examples.operator_training_cohort_case_cv
python -m examples.operator_training_cohort_case_cv --verify-only
```

## 中文

### 结果

本次仅使用原始训练角色中的 37 个工况，按完整工况进行六折折外（OOF）比较。Fourier 特征算子的合并全场 RMSE 最低，为 **0.457 ± 0.011 K**；稠密场 MLP 接近，为 **0.478 ± 0.008 K**，并取得最低 HTF 误差。MLP 在 6 个 **Parameter 2** 工况上误差更低；Fourier 特征算子在 **Parameter 1** 和总体 SMA 场上领先。确定性 POD/Ridge 基线的全场 RMSE 为 **1.153 K**。

| 模型 | 架构 | 可训练参数量 | 全场 RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---|---:|---:|---:|---:|
| POD/Ridge | 每折训练集拟合 POD，秩 16；Ridge 系数回归，α = 1 | — | 1.153 | 0.839 | 1.398 |
| 稠密场 MLP | 220 → 128 → 128 → 10,100；GELU；固定网格残差输出 | 1,347,700 | 0.478 ± 0.008 | 0.564 ± 0.012 | **0.375 ± 0.004** |
| DeepONet | 分支 220 → 128 → 128 → 128；坐标主干 3 → 128 → 128 → 64 | 86,592 | 0.708 ± 0.050 | 0.632 ± 0.035 | 0.776 ± 0.062 |
| Fourier 特征算子 | 同一分支网络；23 维 Fourier 坐标主干 23 → 128 → 128 → 64 | 89,152 | **0.457 ± 0.011** | **0.442 ± 0.026** | 0.472 ± 0.012 |

神经模型数值为 3 个初始化种子各自合并 OOF 预测后的均值 ± 样本标准差；该标准差不是按工况计算的置信区间。POD/Ridge 为确定性模型，仅报告一次。

| 对外分组名称 | POD/Ridge | 稠密场 MLP | DeepONet | Fourier 特征算子 |
|---|---:|---:|---:|---:|
| Parameter 1 全场 RMSE (K) | 1.068 | 0.432 ± 0.011 | 0.643 ± 0.047 | **0.397 ± 0.009** |
| Parameter 2 全场 RMSE (K) | 1.517 | **0.669 ± 0.002** | 0.976 ± 0.064 | 0.689 ± 0.026 |

每折留出 1 个 Parameter 2 完整工况，以及 5 或 6 个 Parameter 1 完整工况。因此，6 个 Parameter 2 工况在 OOF 结果中各贡献 1 个留出工况。这是小样本组内对照，不能证明模型可迁移到未见参数集。所有模型的入口场最大误差均为 **0 K**。

### 数据与模型契约

源归档包含 63 个单循环工况，场网格固定为 50 × 101。冻结的数据角色为 37 个训练工况、13 个校准工况和 13 个测试工况。本研究只读取 37 个训练工况的场数组，没有读取校准或测试场数组，也没有调整其数据角色。训练队列包含 31 个 Parameter 1 和 6 个 Parameter 2 工况，共形成阶段 2、阶段 4 的 74 条场记录。

每个模型接收 220 个输入：两场的 202 个观测入口温度值、2 个阶段指示量、2 个参数组指示量、6 个几何/运行控制量以及 8 个因果侧状态。模型预测 50 × 101 网格上的双通道残差场。所有模型使用同一时间门控，使预测入口场与观测入口场严格一致。

POD 基、输入尺度和残差尺度均只在各折训练工况上拟合。神经模型统一使用 CPU float64、全批量 AdamW、学习率 1 × 10⁻³、权重衰减 1 × 10⁻⁵、梯度裁剪阈值 1、每次拟合 150 次更新和 3 个固定种子。共完成 54 次神经拟合和 6 次 POD/Ridge 拟合，实际运行 **21.1 分钟**，物理求解器调用为零。

### 结果边界与后续工作

Fourier 特征算子取得最低合并全场和 SMA 误差，参数量更大的 MLP 取得最低 HTF 误差，并在 Parameter 2 上略优。DeepONet 在本轮对照中高于其他神经候选。这些结果支持将 Fourier 特征算子和 MLP 保留为 WP4 的互补候选，但不足以替换项目默认模型。本次工况级交叉验证基于规模较小、经过筛选的既有数据队列；每折都包含两个参数组中的训练工况。因此，本结果不构成材料迁移、独立泛化、长时滚动、网格迁移或能量闭合证据。

当前归档包含两个对外参数组，几何和运行控制量以连续值进入模型。归档中没有第三个独立参数组；增加新的离散参数组需要另外取得数据或批准新的仿真预算。

本次的 Fourier 特征算子是使用 Fourier 坐标嵌入的分支—主干网络，与频域卷积的 FNO2D 不同。随后已在完全相同的六折、三种子和每次 150 次更新预算下完成 FNO2D 对照：18 次拟合耗时 **139.3 分钟**，未读取校准或测试场，也未调用物理求解器。FNO2D 全场 RMSE 为 **0.684 ± 0.077 K**，低于 DeepONet（0.708 ± 0.050 K），但高于 Fourier 特征算子（0.457 ± 0.011 K）和稠密场 MLP（0.478 ± 0.008 K）；因此保留为研究候选，不晋级为默认模型。完整结果、限制和回放证据见 [WP4 同折 FNO2D 对照](WP4_FNO2D_TRAINING_ROLE_CV_20261202.md)。

### 证据与复核

- [冻结协议和六折工况划分](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/protocol.json)
- [OOF 指标和模型汇总](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/summary.json)
- [检查点独立回放审计](../evidence/local_studies/operator_training_cohort_case_cv_20261202_r1/verification.json)
- [训练与仅复核运行脚本](../examples/operator_training_cohort_case_cv.py)

在仓库根目录依次运行预检、训练和独立回放核验：

```powershell
python -m examples.operator_training_cohort_case_cv --preflight
python -m examples.operator_training_cohort_case_cv
python -m examples.operator_training_cohort_case_cv --verify-only
```
