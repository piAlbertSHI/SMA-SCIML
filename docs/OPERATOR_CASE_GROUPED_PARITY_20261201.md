# Case-grouped operator comparison / 按工况分组的算子对照

## English

### Finding

On the same four case-grouped folds, the dense field MLP achieved the lowest pooled out-of-fold RMSE (**0.840 ± 0.019 K**). The Fourier-feature operator was close (**0.867 ± 0.021 K**) with about fifteen times fewer trainable parameters. DeepONet reached **1.014 ± 0.013 K**. These three candidates outperform the matched rank-16 POD/Ridge result (**1.685 K**). After input-scale correction, FNO2D reached **1.933 ± 0.229 K**, improving **45.1%** over its original raw-entry run (**3.518 ± 0.271 K**) but remaining above POD/Ridge. This is a small-cohort architecture screen, not evidence for a default-model change or independent generalization.

### Models and results

All candidates take 11 recorded controls and the observed two-channel entry field. The learned candidates predict a residual over the 50 × 101 time-space grid and multiply it by the same time gate, preserving the observed entry exactly. The entry maximum error was zero for every model.

| Model | Architecture | Trainable parameters | Full-field RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---|---:|---:|---:|---:|
| Dense field MLP | `213 → 128 → 128 → 10,100`; fixed-grid output | 1,346,804 | **0.840 ± 0.019** | 0.979 ± 0.025 | **0.674 ± 0.012** |
| Fourier-feature operator | Branch `213 → 128 → 128 → 128`; coordinate trunk `23 → 128 → 128 → 64` | 88,256 | 0.867 ± 0.021 | **0.958 ± 0.022** | 0.765 ± 0.022 |
| DeepONet | Branch `213 → 128 → 128 → 128`; coordinate trunk `3 → 128 → 128 → 64` | 85,696 | 1.014 ± 0.013 | 1.052 ± 0.010 | 0.974 ± 0.020 |
| POD/Ridge | Training-only POD, rank 16; Ridge `alpha = 1` | — | 1.685 | 1.712 | 1.657 |
| Space-time FNO2D, normalized entry | Three spectral residual blocks; fold-local entry and control scaling | 93,650 | 1.933 ± 0.229 | 2.306 ± 0.390 | 1.455 ± 0.091 |
| Space-time FNO2D, original raw entry | Same architecture; historical input scaling | 93,650 | 3.518 ± 0.271 | 4.269 ± 0.435 | 2.548 ± 0.112 |
| Entry persistence | Repeat the observed entry field | — | 4.918 | 6.155 | 3.238 |

Neural values are the mean ± sample standard deviation across three initializations, after pooling each seed's out-of-fold predictions. The deterministic baselines have one pooled score. Seed variation is not a confidence interval over cases.

| Model | Parameter 1 full-field RMSE (K) | Parameter 2 full-field RMSE (K) |
|---|---:|---:|
| Dense field MLP | 0.429 ± 0.006 | 1.108 ± 0.028 |
| Fourier-feature operator | 0.470 ± 0.011 | 1.133 ± 0.031 |
| DeepONet | 0.605 ± 0.023 | 1.300 ± 0.014 |
| POD/Ridge | 0.958 | 2.182 |
| Space-time FNO2D, normalized entry | 0.795 ± 0.150 | 2.611 ± 0.337 |
| Space-time FNO2D, original raw entry | 2.119 ± 0.293 | 4.499 ± 0.287 |
| Entry persistence | 3.530 | 5.992 |

The gap between the two recorded parameter groups is descriptive. It does not isolate a causal material effect or establish performance on an unseen parameter set.

![Out-of-fold full-field and channel errors across matched models](../assets/research_v1/operator_case_grouped_parity_20261201_r2.png)

The matched-input follow-up and its within-FNO2D scaling comparison are shown separately in [this figure](../assets/research_v1/operator_case_grouped_fno2d_normalized_20261201_r1.png).

### Evaluation protocol

The archive contains eight complete two-cycle training cases, four in each report-facing group, and 32 field records. Four fixed folds each hold out one complete case from Parameter 1 and one from Parameter 2. Every fit trains on six complete cases (24 records) and validates on two complete cases (8 records). No validation case contributes to training or preprocessing.

The MLP, DeepONet and Fourier-feature operator were trained from scratch on CPU in float64, with full-batch AdamW for **150 updates per fit**, learning rate `1e-3`, weight decay `1e-5`, gradient clipping at `1.0`, and seeds `20261121`, `20261122` and `20261123`. This produced 36 fits and took **18.68 minutes**. Control, entry-field and residual scales were fitted separately within each training fold. The models share the same normalized residual-field loss and hard entry gate; their parameter counts and per-update compute are not matched.

The normalized FNO2D follow-up used the same CPU float64, optimizer settings, three seeds, four folds and 150 updates, producing 12 fits in **33.69 cumulative fit minutes** (**33.87 minutes wall time**). It changed the entry-field scaling and corresponding physical residual mapping while keeping the FNO2D configuration fixed.

The original FNO2D and POD/Ridge results are reused from the verified case-grouped capacity screen. The original FNO2D standardized the controls but passed entry temperatures in raw units. A follow-up then repeated only the 93,650-parameter FNO2D on the exact same four folds and three seeds, standardizing both controls and the two-channel entry field from each fold's training cases. It also used the same per-channel residual RMS target scale and normalized residual-field loss as the MLP, DeepONet and Fourier-feature operator. This input-scale correction reduced FNO2D pooled field RMSE by **45.1%**, from **3.518 ± 0.271 K** to **1.933 ± 0.229 K**. The normalized FNO2D remains above the same-fold POD/Ridge baseline (**1.685 K**) and the three branch-trunk/fixed-grid neural candidates. The old raw-entry score is retained as a within-architecture preprocessing reference, not treated as an apples-to-apples architecture result.

### Integrity and limits

The official historical test labels were not loaded, no physical solver was called, and no checkpoint was promoted. All 36 MLP/DeepONet/Fourier-feature checkpoints and all 12 normalized FNO2D checkpoints were replayed. The normalized FNO2D replay maximum was zero, with all reported pooled metrics and artifact hashes recomputed in a separate verify-only pass that made zero training and solver calls. The other 36 checkpoints retain their independently verified maximum difference of `5.68 × 10⁻¹⁴`, below the `1 × 10⁻¹²` tolerance.

The MLP's lower internal-fold error comes with **1.35 million** parameters, compared with about **86–88 thousand** for the two branch-trunk operators and **93,650** for FNO2D. The Fourier-feature candidate is the most compact of the branch-trunk candidates and was within `0.027 K` of the MLP in pooled field RMSE. Input standardization now matches across the four neural candidates, but their output parameterizations and per-update compute remain different; the MLP predicts the fixed grid directly, the branch-trunk models evaluate coordinates, and FNO2D mixes the regular time-space grid spectrally. More cases, an untouched compatible cohort, equalized compute or capacity, and a preregistered frozen confirmation are needed before choosing a project default. These scores do not establish mesh transfer, long-horizon rollout accuracy, energy closure, or transfer to an unseen parameter group.

### Evidence and reproduction

- [Protocol, folds and source hashes](../evidence/local_studies/operator_case_grouped_parity_20261201_r2/protocol.json)
- [Metrics and comparison summary](../evidence/local_studies/operator_case_grouped_parity_20261201_r2/summary.json)
- [Checkpoint replay verification](../evidence/local_studies/operator_case_grouped_parity_20261201_r2/verification.json)
- [Training entry point](../examples/operator_case_grouped_parity.py)
- [Figure generator](../examples/plot_operator_case_grouped_parity.py)
- [Normalized FNO2D protocol and results](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/summary.json)
- [Normalized FNO2D checkpoint verification](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/verification.json)
- [Post-run audit correction record](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/verification_correction.json)
- [Normalized FNO2D training, audit-binding and figure scripts](../examples/fno2d_normalized_operator_parity.py), [audit binder](../examples/bind_normalized_fno2d_verification_correction.py), [plot generator](../examples/plot_operator_case_grouped_fno2d_normalized.py)

## 中文

### 结果

在完全相同的四折工况分组上，稠密场 MLP 的汇总折外 RMSE 最低，为 **0.840 ± 0.019 K**。Fourier 特征算子为 **0.867 ± 0.021 K**，参数量约少 15 倍；DeepONet 为 **1.014 ± 0.013 K**。这三个候选优于同折 rank-16 POD/Ridge（**1.685 K**）。入口尺度修正后的 FNO2D 为 **1.933 ± 0.229 K**，比其原始入口流程（**3.518 ± 0.271 K**）改善 **45.1%**，但仍高于 POD/Ridge。这只是小样本架构筛选，不能据此更换默认模型或宣称独立泛化。

### 模型与指标

所有候选模型使用 11 个归档控制量和实测入口双通道温度场作为输入，在 50 × 101 时空网格上预测残差，并使用相同时间门；因此入口温度被严格保留。所有模型的入口最大误差均为零。

| 模型 | 架构 | 可训练参数 | 全场 RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---|---:|---:|---:|---:|
| 稠密场 MLP | `213 → 128 → 128 → 10,100`；固定网格输出 | 1,346,804 | **0.840 ± 0.019** | 0.979 ± 0.025 | **0.674 ± 0.012** |
| Fourier 特征算子 | 分支 `213 → 128 → 128 → 128`；坐标干路 `23 → 128 → 128 → 64` | 88,256 | 0.867 ± 0.021 | **0.958 ± 0.022** | 0.765 ± 0.022 |
| DeepONet | 分支 `213 → 128 → 128 → 128`；坐标干路 `3 → 128 → 128 → 64` | 85,696 | 1.014 ± 0.013 | 1.052 ± 0.010 | 0.974 ± 0.020 |
| POD/Ridge | 仅训练折拟合 POD，rank 16；Ridge `alpha = 1` | — | 1.685 | 1.712 | 1.657 |
| 时空 FNO2D，入口标准化 | 三个频谱残差块；折内标准化入口和控制量 | 93,650 | 1.933 ± 0.229 | 2.306 ± 0.390 | 1.455 ± 0.091 |
| 时空 FNO2D，原始入口 | 相同架构；历史输入尺度 | 93,650 | 3.518 ± 0.271 | 4.269 ± 0.435 | 2.548 ± 0.112 |
| 入口持久化 | 将实测入口场沿时间重复 | — | 4.918 | 6.155 | 3.238 |

神经模型结果为三个随机初始化分别汇总折外预测后的均值 ± 样本标准差。该标准差只表示种子差异，不是工况总体的置信区间。确定性基线各有一个汇总分数。

| 模型 | Parameter 1 全场 RMSE (K) | Parameter 2 全场 RMSE (K) |
|---|---:|---:|
| 稠密场 MLP | 0.429 ± 0.006 | 1.108 ± 0.028 |
| Fourier 特征算子 | 0.470 ± 0.011 | 1.133 ± 0.031 |
| DeepONet | 0.605 ± 0.023 | 1.300 ± 0.014 |
| POD/Ridge | 0.958 | 2.182 |
| 时空 FNO2D，入口标准化 | 0.795 ± 0.150 | 2.611 ± 0.337 |
| 时空 FNO2D，原始入口 | 2.119 ± 0.293 | 4.499 ± 0.287 |
| 入口持久化 | 3.530 | 5.992 |

两个已记录参数组之间的差异仅作描述，不能据此分离因果材料效应，也不能证明模型适用于未见参数组。

![相同工况折上的全场与分通道误差比较](../assets/research_v1/operator_case_grouped_parity_20261201_r2.png)

匹配输入尺度后的 FNO2D 对照及其架构内预处理差异见[补充图](../assets/research_v1/operator_case_grouped_fno2d_normalized_20261201_r1.png)。

### 评价协议

归档训练数据包含 8 个完整两循环工况，每组各 4 个，共 32 条温度场记录。固定四折中，每折完整留出 Parameter 1 与 Parameter 2 各一个工况。每个模型拟合使用另外 6 个完整工况（24 条记录），并在留出的 2 个完整工况（8 条记录）上评价。验证工况不会用于训练或预处理。

MLP、DeepONet 和 Fourier 特征算子使用 CPU float64 从头训练；每次拟合采用全批次 AdamW **150 次更新**，学习率 `1e-3`、权重衰减 `1e-5`、梯度裁剪阈值 `1.0`，种子为 `20261121`、`20261122` 和 `20261123`。共完成 36 次拟合，用时 **18.68 分钟**。控制量、入口场和残差尺度均仅使用对应折的训练数据拟合。候选共享归一化残差场损失和硬入口门控，但参数量与每次更新计算量并未配平。

入口标准化 FNO2D 后续使用相同 CPU float64、优化器参数、三种子、四折和每次 150 次更新，共完成 12 次拟合，累计训练 **33.69 分钟**（墙钟 **33.87 分钟**）。仅改变入口场的缩放和对应物理残差映射，FNO2D 配置保持固定。

原始 FNO2D 与 POD/Ridge 指标复用已核验的工况分组筛选。原 FNO2D 标准化了控制量，但入口温度保持原始单位。后续仅对 93,650 参数的 FNO2D 按完全相同的四折和三个种子重训，每折只用训练工况拟合控制量和双通道入口场的尺度；每折还使用与 MLP、DeepONet 和 Fourier 特征算子相同的逐通道残差 RMS 尺度及归一化残差场损失。该输入尺度修正使 FNO2D 汇总折外全场 RMSE 降低 **45.1%**，从 **3.518 ± 0.271 K** 降至 **1.933 ± 0.229 K**。标准化后的 FNO2D 仍高于同折 POD/Ridge（**1.685 K**）以及三个神经候选。原始入口分数保留为 FNO2D 架构内部的预处理参照，不作为严格架构比较结果。

### 完整性与边界

未读取历史正式测试标签，没有调用物理求解器，也没有晋级任何检查点。36 个 MLP/DeepONet/Fourier 特征检查点和 12 个标准化 FNO2D 检查点均已回放。标准化 FNO2D 的独立只核验流程确认回放最大差值为 0，并重新计算汇总指标和文件哈希；未新增训练或物理求解调用。其他 36 个检查点此前已独立验证，最大预测差值为 `5.68 × 10⁻¹⁴`，低于 `1 × 10⁻¹²` 容差。

MLP 的折外误差最低，但参数量达到 **135 万**；分支—干路算子约 **8.6–8.8 万**，FNO2D 为 **93,650**。Fourier 特征算子在分支—干路候选中最紧凑，全场 RMSE 与 MLP 相差 `0.027 K`。四种神经候选的输入标准化现已匹配，但输出参数化和每次更新计算量仍有差异：MLP 直接预测固定网格，分支—干路模型逐坐标计算，FNO2D 在规则时空网格上做频谱混合。正式确定默认模型前仍需更多工况、未触碰的兼容确认集、配平计算量或模型容量，以及预先冻结的验证方案。当前分数不能证明网格迁移、长时自主推进、能量闭合或未见参数组迁移。

### 证据与复现

- [实验协议、折分配与源文件哈希](../evidence/local_studies/operator_case_grouped_parity_20261201_r2/protocol.json)
- [指标与对照汇总](../evidence/local_studies/operator_case_grouped_parity_20261201_r2/summary.json)
- [检查点回放核验](../evidence/local_studies/operator_case_grouped_parity_20261201_r2/verification.json)
- [训练入口](../examples/operator_case_grouped_parity.py)
- [绘图脚本](../examples/plot_operator_case_grouped_parity.py)
- [标准化 FNO2D 协议与结果](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/summary.json)
- [标准化 FNO2D 检查点核验](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/verification.json)
- [训练结束后的审计修订记录](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/verification_correction.json)
- [标准化 FNO2D 训练、审计绑定和绘图脚本](../examples/fno2d_normalized_operator_parity.py)、[审计绑定脚本](../examples/bind_normalized_fno2d_verification_correction.py)、[补充图生成脚本](../examples/plot_operator_case_grouped_fno2d_normalized.py)
