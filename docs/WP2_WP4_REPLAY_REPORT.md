# WP2–WP4 existing-data replay report / WP2–WP4 既有数据回放报告

This report describes the current learning contracts recovered from the
archived 63-condition corpus. It is a local research baseline. The source
dataset remains in the adjacent `gx101r1` workspace and was not copied into
this repository.

本报告说明从归档 63 工况数据集中恢复的学习契约。它是本地研究基线，
源数据仍保存在相邻的 `gx101r1` 工作区，没有复制到本仓库。

## Data and protocol / 数据与协议

| Item / 项目 | Value / 数值 |
|---|---|
| Conditions / 工况数 | 63 |
| Split / 划分 | 37 train, 13 calibration, 13 test |
| Observed transitions / 观测转移 | 252 |
| Operator stages / 算子阶段 | 126 |
| Training / 训练 | 300 epochs, seed `20260910`, existing data only |
| Solver calls / 求解器调用 | 0 |
| Checkpoint replay / 检查点回放 | WP2, WP3 and WP4 exact |

The split is by physical condition. Normalization and conformal calibration
use the training and calibration partitions only. All 13 test conditions are
Parameter 1, so the replay does not support an unseen-Parameter 2 generalization claim.

划分按物理工况进行。归一化和保序区间校准只使用训练集和校准集。13 个测试
工况全部为 Parameter 1，因此该回放不能支持未见 Parameter 2 的泛化结论。

## WP2 scalar proxy / WP2 标量代理

The proxy uses seven inputs. Five describe geometry and operating conditions,
and two are one-hot material indicators. The neural model is a train-only
standardized MLP with architecture **7 → 32 → 32 → 5**, SiLU activations and
an AdamW optimizer. The saved network has **1,477 trainable parameters**. The
five outputs are `Qcool`, `Wpump`, `COP`, `SCP` and the maximum hot–cold
temperature difference. A Ridge model is retained as a linear baseline.

代理使用七个输入。五个输入描述几何和运行条件，两个输入为材料指示变量。
神经模型先按训练集标准化，结构为 **7 → 32 → 32 → 5**，激活函数为 SiLU，
优化器为 AdamW，保存的网络包含 **1,477 个可训练参数**。五个输出为
`Qcool`、`Wpump`、`COP`、`SCP` 和最大冷热端温差。Ridge 模型作为线性基线保留。

An auxiliary training-method screen used the same inputs and fixed folds but added
the positive total-work output to form a six-output **7 → 32 → 32 → 6** MLP.
The training loss included a softplus-denominator COP identity penalty. Across
two training policies, two penalty strengths, four folds and three seeds, all
48 candidates replayed exactly and used zero solver calls. The identity residual
decreased, but COP RMSE did not pass the predeclared improvement gate, so the
five-output direct model above remains the reference. This is a method diagnostic,
not an additional default checkpoint; see [the WP2 reliability audit](WP2_SCALAR_RELIABILITY.md).

补充的训练方法筛选沿用相同输入和固定划分，并增加正总功输出，形成六输出
**7 → 32 → 32 → 6** MLP。训练损失加入带 softplus 正分母的 COP 恒等约束。
两种训练策略、两个约束强度、四折和三种子共 48 个候选均精确回放，物理求解器
调用为零。恒等残差下降，但 COP RMSE 未通过预设改善门，因此上面的五输出直接
模型继续作为参考。该结果是方法诊断，不是新增默认检查点，详见[WP2 可靠性审计](WP2_SCALAR_RELIABILITY.md)。

| Test RMSE / 测试 RMSE | Neural / 神经模型 | Ridge |
|---|---:|---:|
| `Qcool_J` | 0.2832 | 0.5142 |
| `Wpump_J` | 4.31×10⁻⁵ | 9.59×10⁻⁵ |
| `COP` | 0.0265 | 0.0627 |
| `SCP_W_per_kg` | 23.43 | 23.59 |
| `deltaT_hot_cold_max_K` | 0.0276 | 0.0622 |

Subsequent case-status reconciliation identified one of the 13 historical
test conditions as invalid. The table reproduces the archived all-row numerical
benchmark and includes that condition; these values are not valid-only
performance estimates. See the [failure-label reconciliation](WP2_SCALAR_RELIABILITY.md)
for the status audit. This replay has no failure-class prediction target, so a
reliability classifier is non-identifiable. Its calibrated intervals describe
the historical numerical split and are not acceptance intervals for valid designs.

后续工况状态对账确认，历史 13 个测试工况中有 1 个无效工况。表格保留归档的
全记录数值基准，也包含该工况；这些数值不是仅对有效工况计算的性能估计。状态
审计见[失败标签对账](WP2_SCALAR_RELIABILITY.md)。本回放没有失败类别预测目标，
因此无法辨识可靠性分类器。保序区间只描述历史数值切分，不是面向有效设计的接受区间。

## WP3 physical–neural state space / WP3 物理—神经状态空间

WP3 combines a causal delta-state baseline with four stage-specific residual
MLPs. Each residual head uses a 426-dimensional causal feature vector,
two 32-wide SiLU hidden layers, and a stage-specific state output. The four
saved residual heads contain 82,904 neural parameters in total. Hard stage
masks and admissibility rules remain explicit in the state-space contract.

WP3 将因果增量状态基线与四个阶段专用残差 MLP 结合。每个残差头接收 426 维
因果特征，包含两个宽度为 32 的 SiLU 隐藏层，并输出对应阶段的状态量。四个
保存的残差头共含 82,904 个神经参数。状态空间契约继续显式保留阶段掩码和
可接受性规则。

The four-stage test RMSE against the stage-mean reference is 0.109, 0.116,
0.288 and 0.160 K for stages 1–4. The rollout stays finite and preserves the
declared phase bounds. The initialization is record-derived, so this is a
state-propagation diagnostic rather than an independently causal multicycle
forecast.

相对于阶段均值参考，四阶段测试 RMSE 依次为 0.109、0.116、0.288 和 0.160 K。
滚动预测保持有限并满足声明的相分数边界。初始状态来自记录，因此该结果属于
状态传播诊断，不能解释为独立因果的多循环预测。

## WP4 spatiotemporal operator / WP4 时空神经算子

WP4 uses a rank-4 POD representation for the SMA and HTF fields and a shared
coefficient MLP with architecture **221 → 32 → 32 → 8**. The eight outputs
represent the four POD coefficients for each field. The saved coefficient
network contains **8,424 trainable parameters**. Inference uses the fixed
50×101 stage grid and the cycle-invariant policy recorded in the checkpoint.

WP4 对 SMA 和 HTF 场使用秩为 4 的 POD 表示，并使用共享系数 MLP，结构为
**221 → 32 → 32 → 8**。八个输出对应两个场各自的四个 POD 系数。保存的系数
网络包含 **8,424 个可训练参数**。推理使用固定的 50×101 阶段网格，并遵循
checkpoint 中记录的循环不变策略。

| Test field RMSE / 测试场 RMSE | Heat-rejection stage / 放热阶段 | Cooling stage / 冷却阶段 |
|---|---:|---:|
| SMA | 0.1655 K | 0.1484 K |
| HTF | 0.1289 K | 0.1164 K |

The operator is a fixed-grid field emulator. It does not establish
mesh-independent transfer, unseen-material transfer or an energy-to-COP map.

该算子是固定网格场模拟器，不能据此宣称网格无关迁移、未见材料迁移或由能量
直接预测 COP。

## Verification boundary / 核验边界

The independent learning-integrity audit recomputes data hashes, condition
splits, train-only fitting, saved prediction errors and checkpoint replay. The
portable recovery record is
[replay.json](../evidence/local_studies/wp2_wp4_replay_recovery_20261127_r2/replay.json).
The full result bundle and audit are under
`evidence/local_studies/wp2_wp4_existing_replay_20261127_r2/`.

独立学习完整性审计重新核对数据哈希、工况划分、训练集拟合、保存预测误差和
checkpoint 回放。可移植恢复记录见
[replay.json](../evidence/local_studies/wp2_wp4_replay_recovery_20261127_r2/replay.json)。
完整结果包和审计位于 `evidence/local_studies/wp2_wp4_existing_replay_20261127_r2/`。

Open work remains independent material and grid coverage, invalid-class failure
labels, physical energy closure, independent long-horizon truth and frozen
new-design validation.

仍待完成的工作包括独立材料与网格覆盖、无效类别失败标签、物理能量闭合、独立
长时真值和新设计冻结验证。
