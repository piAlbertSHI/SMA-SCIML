# WP4 matched FNO2D comparison / WP4 同折 FNO2D 对照

## English

### Result

FNO2D was trained on the same six complete-condition folds as the existing MLP, DeepONet, Fourier-feature operator and POD/Ridge comparison. Only the 37 conditions assigned to the training role were used. The six-fold, three-seed screen completed 18 fits at 150 updates per fit in **139.3 minutes**. Calibration and test field arrays remained sealed, and the physical solver was called zero times.

| Model | Trainable parameters | Full-field RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---:|---:|---:|---:|
| FNO2D | 93,762 | 0.684 ± 0.077 | 0.725 ± 0.099 | 0.640 ± 0.061 |
| Fourier-feature operator | 89,152 | **0.457 ± 0.011** | **0.442 ± 0.026** | 0.472 ± 0.012 |
| Dense field MLP | 1,347,700 | 0.478 ± 0.008 | 0.564 ± 0.012 | **0.375 ± 0.004** |
| DeepONet | 86,592 | 0.708 ± 0.050 | 0.632 ± 0.035 | 0.776 ± 0.062 |
| POD/Ridge | — | 1.153 | 0.839 | 1.398 |

Neural values are means ± sample standard deviations across three seeds after pooling each seed's out-of-fold (OOF) predictions. The standard deviations describe seed variation, not confidence intervals over conditions. POD/Ridge is deterministic.

| Report-facing group | FNO2D | Fourier-feature operator | Dense field MLP | DeepONet | POD/Ridge |
|---|---:|---:|---:|---:|---:|
| Parameter 1 full-field RMSE (K) | 0.429 ± 0.071 | **0.397 ± 0.009** | 0.432 ± 0.011 | 0.643 ± 0.047 | 1.068 |
| Parameter 2 full-field RMSE (K) | 1.391 ± 0.122 | 0.689 ± 0.026 | **0.669 ± 0.002** | 0.976 ± 0.064 | 1.517 |

FNO2D's pooled full-field RMSE is slightly lower than DeepONet's, but materially higher than the Fourier-feature operator's and the dense MLP's. Its Parameter 2 error is the main weakness: one held-out Parameter 2 condition scored **2.875 ± 0.315 K**, compared with **0.987 ± 0.018 K** for the Fourier-feature operator and **0.905 ± 0.016 K** for the dense field MLP on the same condition. Saved-OOF localization found exact entry-field preservation, late signed drift in both SMA stages with opposite signs, and a large early HTF error that decays. A subsequent input-range audit found pressure extrapolation in this condition but no out-of-range value among its eight side-state inputs. A paired one-seed log-pressure screen did not improve full-field or SMA error. These are post-hoc diagnostics and do not establish a cause or justify tuning on the same folds. See the [bilingual localization report](WP4_FNO2D_PARAMETER2_ERROR_LOCALIZATION_20261202.md) and [input diagnostics](WP4_FNO2D_PARAMETER2_INPUT_DIAGNOSTICS_20261202.md).

### Architecture and training contract

The model maps 18 fold-standardized stage, parameter-group, geometry, operating-control and causal side-state features together with a two-channel, 101-node observed entry field to two temperature fields on a 50 × 101 time-space grid. The entry field is standardized using training-fold rows only. The network lifts the entry field and grid coordinates to width 16, applies three spectral layers with 6 temporal and 10 spatial Fourier modes, adds a local pointwise convolutional path and a condition-dependent channel bias, then projects to the two output channels. An exponential time gate preserves the observed stage-entry field exactly.

The six stratified folds hold out one complete Parameter 2 condition and five or six Parameter 1 conditions each. Each fold has 60 or 62 training stage records. POD bases, input means and scales, and residual scales are fitted using that fold's training conditions only. Training uses CPU float64, full-batch AdamW, learning rate 1 × 10⁻³, weight decay 1 × 10⁻⁵, gradient clipping at 1 and 150 updates per fit. The FNO2D candidate has 93,762 trainable parameters.

### Verification and limits

All **18/18 checkpoints** passed an independent replay audit. The maximum prediction difference was **0 K** at the saved precision, the exact-entry gate error was **0 K**, OOF scores were recomputed, and the evidence-file hashes matched. The protocol and verification record bind the dataset and fold assignments to the preceding verified comparison.

A read-only fit-gap audit then recomputed predictions on each fit's own fold-training records and compared them with the saved held-out predictions. The mean full-field RMSE was 0.559 K on training records and 0.628 K on held-out records. Most of the aggregate gap was modest; the clear exception was one high-pressure Parameter 2 condition in fold 6 (2.875 K held out versus 0.714 K across the fold's Parameter 2 training cases). Its pressure exceeded that fold's training range. The audit replayed all 18 checkpoints exactly and made no new training or solver calls. This post-hoc diagnostic does not establish pressure causality or imply that longer training would resolve the case. See the [bilingual fit-gap audit](WP4_FNO2D_TRAINING_FIT_GAP_20261202.md).

This is training-role cross-validation on 37 selected existing conditions. Parameter 2 contributes only six conditions, with one held out per fold. Both groups are represented in every fold, so this does not test transfer to an unseen parameter set. It also does not establish official test performance, long-horizon rollout accuracy, grid transfer, energy closure or physical-solver replacement. FNO2D is therefore retained as a research candidate and is not promoted as the default model.

### Evidence and replay

- [Six-fold protocol and fold assignments](../evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/protocol.json)
- [OOF scores and artifact hashes](../evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/summary.json)
- [Independent checkpoint replay audit](../evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/verification.json)
- [FNO2D training and verification runner](../examples/fno2d_training_role_case_cv.py)
- [Model comparison figure](../assets/research_v1/fno2d_training_role_case_cv_20261202.png)

Replay the saved checkpoints and metrics from the repository root:

```powershell
python -m examples.fno2d_training_role_case_cv --verify-only
```

## 中文

### 结果

FNO2D 使用与既有 MLP、DeepONet、Fourier 特征算子和 POD/Ridge 完全相同的六折完整工况划分进行训练。数据仅来自原分配给训练角色的 37 个工况。六折、三个种子共完成 18 次拟合，每次 150 次更新，总耗时 **139.3 分钟**。校准和测试场数组保持封存，物理求解器调用为零。

| 模型 | 可训练参数量 | 全场 RMSE (K) | SMA RMSE (K) | HTF RMSE (K) |
|---|---:|---:|---:|---:|
| FNO2D | 93,762 | 0.684 ± 0.077 | 0.725 ± 0.099 | 0.640 ± 0.061 |
| Fourier 特征算子 | 89,152 | **0.457 ± 0.011** | **0.442 ± 0.026** | 0.472 ± 0.012 |
| 稠密场 MLP | 1,347,700 | 0.478 ± 0.008 | 0.564 ± 0.012 | **0.375 ± 0.004** |
| DeepONet | 86,592 | 0.708 ± 0.050 | 0.632 ± 0.035 | 0.776 ± 0.062 |
| POD/Ridge | — | 1.153 | 0.839 | 1.398 |

神经模型数值为三个种子各自合并折外（OOF）预测后的均值 ± 样本标准差。标准差表示种子间波动，不是按工况计算的置信区间。POD/Ridge 为确定性模型。

| 对外参数组 | FNO2D | Fourier 特征算子 | 稠密场 MLP | DeepONet | POD/Ridge |
|---|---:|---:|---:|---:|---:|
| Parameter 1 全场 RMSE (K) | 0.429 ± 0.071 | **0.397 ± 0.009** | 0.432 ± 0.011 | 0.643 ± 0.047 | 1.068 |
| Parameter 2 全场 RMSE (K) | 1.391 ± 0.122 | 0.689 ± 0.026 | **0.669 ± 0.002** | 0.976 ± 0.064 | 1.517 |

FNO2D 的合并全场 RMSE 略低于 DeepONet，但明显高于 Fourier 特征算子和稠密场 MLP。其主要弱点集中在 Parameter 2：一个留出工况上的误差为 **2.875 ± 0.315 K**；同一工况下，Fourier 特征算子为 **0.987 ± 0.018 K**，稠密场 MLP 为 **0.905 ± 0.016 K**。已保存 OOF 定位显示入口场被精确保留，两个 SMA 阶段在后段出现方向相反的偏差，HTF 则在入口后早段误差较大并逐步衰减。后续输入范围核查发现该工况压力超出训练折范围，但八项侧状态输入均在范围内。单种子配对对数压力筛查没有改善全场或 SMA 误差。这些事后诊断不能确定误差原因，也不足以支持在同一折分上调参。详见[双语误差定位报告](WP4_FNO2D_PARAMETER2_ERROR_LOCALIZATION_20261202.md)及[输入诊断](WP4_FNO2D_PARAMETER2_INPUT_DIAGNOSTICS_20261202.md)。

### 架构与训练设置

模型将 18 个按折标准化的阶段、参数组、几何、运行控制和因果侧状态特征，与包含两个通道、101 个节点的观测入口场结合，预测 50 × 101 时空网格上的两个温度场。入口场标准化参数仅由训练折拟合。网络将入口场与网格坐标提升至 16 个通道，经由三层频域算子处理；每层保留 6 个时间模态和 10 个空间模态，并结合逐点卷积分支与依赖控制量的通道偏置，最后投影到两个输出通道。指数时间门控使预测场在阶段起点严格等于观测入口场。

六折分层交叉验证每折留出一个完整的 Parameter 2 工况和五至六个 Parameter 1 工况。各折有 60 或 62 条训练阶段记录。POD 基、输入均值与尺度、残差尺度均仅用各自训练工况拟合。训练使用 CPU float64、全批量 AdamW、学习率 1 × 10⁻³、权重衰减 1 × 10⁻⁵、梯度裁剪阈值 1，每次拟合 150 次更新。FNO2D 含 93,762 个可训练参数。

### 复核与结论边界

**18/18 个检查点**均通过独立回放核验。预测最大差值为 **0 K**，入口场门控误差为 **0 K**，OOF 分数已重新计算，证据文件哈希全部一致。协议和核验记录将数据与折分绑定到此前已通过核验的模型对照。

随后进行的只读拟合差距审计，使用每个拟合自身折内的训练记录重新计算预测，并与保存的留出预测比较。训练记录全场 RMSE 均值为 0.559 K，留出记录为 0.628 K；总体差距较小，主要例外是第 6 折一个高压力 Parameter 2 工况（留出误差 2.875 K，该折 Parameter 2 训练工况均值 0.714 K）。其压力超出该折训练范围。审计对 18 个检查点均精确回放，未新增训练或求解器调用。该事后诊断不能证明压力具有因果作用，也不能说明延长训练会解决该工况。详见[双语拟合差距审计](WP4_FNO2D_TRAINING_FIT_GAP_20261202.md)。

本结果是在 37 个经过筛选的既有工况上进行训练角色内交叉验证。Parameter 2 仅含六个工况，每折留出一个；所有折仍包含两个参数组，因此不能证明对未见参数集的迁移能力。本结果也不构成正式测试性能、长时滚动精度、网格迁移、能量闭合或替代物理求解器的证据。因此，FNO2D 保留为研究候选，不晋级为默认模型。

### 证据与回放

- [六折协议和工况划分](../evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/protocol.json)
- [OOF 指标和文件哈希](../evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/summary.json)
- [检查点独立回放核验](../evidence/local_studies/fno2d_training_role_case_cv_20261202_r1/verification.json)
- [FNO2D 训练与复核脚本](../examples/fno2d_training_role_case_cv.py)
- [模型对照图](../assets/research_v1/fno2d_training_role_case_cv_20261202.png)

在仓库根目录回放已保存的检查点和指标：

```powershell
python -m examples.fno2d_training_role_case_cv --verify-only
```
