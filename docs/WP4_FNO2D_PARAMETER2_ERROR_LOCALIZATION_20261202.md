# WP4 FNO2D Parameter 2 error localization / WP4 FNO2D Parameter 2 误差定位

**Status / 状态: completed saved-OOF diagnostic / 已完成存档 OOF 诊断 · 2026-12-02**

## English

### Finding

The largest FNO2D error is isolated to one of the six Parameter 2 conditions in the 37-condition training role. It is the Parameter 2 condition held out in fold 6, identified here by the anonymized fingerprint `4c365b258e742f9abe46e83e68f7e46017d046b17c88831a2f4860757a274fb4`. Its pooled full-field OOF RMSE is **2.875 ± 0.315 K** across three seeds. The next-highest Parameter 2 condition is about **1.09 K**. On the same worst condition, the dense field MLP scores **0.905 ± 0.016 K**, the Fourier-feature operator **0.987 ± 0.018 K**, and DeepONet **1.346 ± 0.122 K**.

| Stage and field | FNO2D (K) | Dense field MLP (K) | Fourier-feature operator (K) | DeepONet (K) |
|---|---:|---:|---:|---:|
| Heat-rejection stage · SMA strip | 3.220 ± 1.182 | 0.981 ± 0.054 | 0.765 ± 0.054 | 1.067 ± 0.091 |
| Heat-rejection stage · HTF | 2.398 ± 0.244 | 0.548 ± 0.010 | 0.745 ± 0.049 | 1.434 ± 0.141 |
| Cooling stage · SMA strip | 3.342 ± 0.277 | 1.373 ± 0.030 | 1.450 ± 0.082 | 1.514 ± 0.083 |
| Cooling stage · HTF | 2.237 ± 0.149 | 0.358 ± 0.019 | 0.807 ± 0.013 | 1.323 ± 0.191 |

The entry field is imposed exactly by the model gate: maximum absolute entry error is **0 K** for every model and seed on this condition. The deterioration therefore appears after the observed stage-entry boundary.

![Seed-pooled OOF error maps for the worst Parameter 2 condition](../evidence/local_studies/fno2d_parameter2_localization_20261202_r4/parameter2_error_localization.png)

### Where the error develops

Time bins exclude the exact entry frame. The first bin covers normalized time 0.02–0.20 and the last covers 0.84–1.00. Signed bias is prediction minus reference; positive values indicate overprediction.

| Stage and field | First-bin RMSE / bias (K) | Last-bin RMSE / bias (K) | Post-entry pattern |
|---|---:|---:|---|
| Heat-rejection stage · SMA strip | 1.79 / +1.48 | 4.30 / +3.89 | Error and overprediction rise toward the end. |
| Heat-rejection stage · HTF | 4.63 / −3.93 | 0.73 / +0.57 | Large early underprediction recovers and changes sign. |
| Cooling stage · SMA strip | 1.58 / −1.34 | 4.57 / −4.27 | Error and underprediction rise toward the end. |
| Cooling stage · HTF | 4.17 / +3.47 | 0.40 / +0.13 | Large early overprediction decays through the stage. |

The spatial bins use normalized spatial coordinates and exclude the exact entry frame; they are not interpreted as radial positions. The largest FNO2D spatial-bin RMSE is **4.27 K** at 0.41–0.60 for Heat-rejection stage SMA strip, **4.47 K** at 0.21–0.40 for Cooling stage SMA strip, and **3.35 K** at 0.81–1.00 for Cooling stage HTF. Heat-rejection stage HTF is highest in the first two bins (3.11 and 3.10 K). The worst 10% of post-entry space-time cells account for **65.7%** and **63.3%** of squared HTF error in Stages 2 and 4, respectively; the corresponding SMA shares are **28.5%** and **27.8%**.

### Static-input range check

A follow-up audit used only the six static controls in `case_index.csv`, restricted to the frozen 37-condition training role. For the worst condition, held out in fold 6, pressure is **1.642 MPa**, above the fold's 31 training conditions (**0.724–1.289 MPa**; mean **0.931 MPa**, population standard deviation **0.169 MPa**). Under the model's fold-local standardization, this is **4.21** training-fold standard deviations above the mean. The other five static controls for this condition remain within their fold-training ranges.

This pressure extrapolation is a plausible contributor to the large error, not a demonstrated cause. The audit did not examine the eight causal side-state inputs, read field arrays, or train a model. Because the condition was identified from the saved OOF errors, this association is post hoc and cannot support a tuning claim on the same folds. The compact input-range evidence is available in the [protocol](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/protocol.json), [summary](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/summary.json), [training-role metadata bundle](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/training_role_case_metadata.json), and [verification record](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/verification.json). Replay it from the repository root with:

```powershell
python -m examples.audit_fno2d_parameter2_input_range --verify-only
```

### Interpretation and boundary

The signed errors reveal stage-dependent temporal drift: the two SMA stages move in opposite directions, while HTF has a strong early error that largely decays. This is a descriptive pattern in one held-out Parameter 2 condition. It does not establish whether the cause is the FNO2D architecture, its training objective, an input feature, or this condition's underlying response. The six-condition OOF cohort is too small to infer transfer to an unseen parameter set. These results were not used to tune or select a model; FNO2D remains a research candidate and is not promoted.

### Audit and replay

The diagnostic checked 72 saved prediction archives: 18 FNO2D and 54 from the three matched neural baselines, covering 888 aligned OOF stage records, each carrying both channels. It verified the frozen folds, case/group labels, identical targets, and finite 2 × 50 × 101 fields. The source studies use the same archived dataset content hash. This diagnostic read only those saved prediction archives and its compact derived bundle; it did not read HDF5 field data, calibration/test fields, or call a physical solver. It made no new training calls.

The compact bundle, protocol, recomputed summary, verification record, and figure are in `evidence/local_studies/fno2d_parameter2_localization_20261202_r4/`. Replay the saved diagnostic from the repository root:

```powershell
python -m examples.analyze_fno2d_parameter2_localization --verify-only
```

This is a post-hoc localization of training-role OOF results, not an independent test. Any corrective training must use a separately frozen validation protocol; these same six OOF outcomes must not be reused to claim a tuned improvement.

## 中文

### 主要发现

FNO2D 的最大误差集中在 37 个训练角色工况中的一个 Parameter 2 工况。该工况是第 6 折留出的 Parameter 2 工况，使用匿名指纹 `4c365b258e742f9abe46e83e68f7e46017d046b17c88831a2f4860757a274fb4` 标识。三个种子下合并全场的折外 RMSE 为 **2.875 ± 0.315 K**。其余五个 Parameter 2 工况中，次高误差约为 **1.09 K**。同一最差工况上，稠密场 MLP 为 **0.905 ± 0.016 K**，Fourier 特征算子为 **0.987 ± 0.018 K**，DeepONet 为 **1.346 ± 0.122 K**。

| 阶段与场 | FNO2D (K) | 稠密场 MLP (K) | Fourier 特征算子 (K) | DeepONet (K) |
|---|---:|---:|---:|---:|
| Heat-rejection stage · SMA strip | 3.220 ± 1.182 | 0.981 ± 0.054 | 0.765 ± 0.054 | 1.067 ± 0.091 |
| Heat-rejection stage · HTF | 2.398 ± 0.244 | 0.548 ± 0.010 | 0.745 ± 0.049 | 1.434 ± 0.141 |
| Cooling stage · SMA strip | 3.342 ± 0.277 | 1.373 ± 0.030 | 1.450 ± 0.082 | 1.514 ± 0.083 |
| Cooling stage · HTF | 2.237 ± 0.149 | 0.358 ± 0.019 | 0.807 ± 0.013 | 1.323 ± 0.191 |

模型门控严格保留观测到的阶段入口场：该工况下所有模型和种子的入口最大绝对误差均为 **0 K**。因此，误差退步出现在入口边界之后。

![最差 Parameter 2 工况的多种子 OOF 误差图](../evidence/local_studies/fno2d_parameter2_localization_20261202_r4/parameter2_error_localization.png)

### 误差出现的位置

时间分箱排除精确入口帧。第一箱对应归一化时间 0.02–0.20，最后一箱对应 0.84–1.00。带符号偏差按“预测值减参考值”计算，正值代表高估。

| 阶段与场 | 第一时间箱 RMSE / 偏差 (K) | 最后时间箱 RMSE / 偏差 (K) | 入口后的变化 |
|---|---:|---:|---|
| Heat-rejection stage · SMA strip | 1.79 / +1.48 | 4.30 / +3.89 | 误差与高估随时间推移增大。 |
| Heat-rejection stage · HTF | 4.63 / −3.93 | 0.73 / +0.57 | 早段明显低估，随后恢复并反向。 |
| Cooling stage · SMA strip | 1.58 / −1.34 | 4.57 / −4.27 | 误差与低估随时间推移增大。 |
| Cooling stage · HTF | 4.17 / +3.47 | 0.40 / +0.13 | 早段明显高估，随后逐步衰减。 |

空间分箱采用归一化空间坐标并排除精确入口帧，不能据此称为径向位置。FNO2D 最大空间分箱 RMSE 分别为：Heat-rejection stage SMA strip 在 0.41–0.60 区间 **4.27 K**，Cooling stage SMA strip 在 0.21–0.40 区间 **4.47 K**，Cooling stage HTF 在 0.81–1.00 区间 **3.35 K**。Heat-rejection stage HTF 在前两个空间箱最高，分别为 3.11 和 3.10 K。入口后时空网格中误差最大的 10% 区域分别贡献 Heat-rejection stage 和 Cooling stage HTF 平方误差的 **65.7%** 和 **63.3%**；SMA 对应占比为 **28.5%** 和 **27.8%**。

### 静态输入范围核查

后续核查仅使用 `case_index.csv` 中属于冻结 37 工况训练角色的六个静态控制量。最差工况由第 6 折留出，其压力为 **1.642 MPa**，高于该折 31 个训练工况的范围（**0.724–1.289 MPa**；均值 **0.931 MPa**，总体标准差 **0.169 MPa**）。按模型的折内标准化方法，该压力高于训练折均值 **4.21 个标准差**。该工况的另外五个静态控制量均位于相应训练折范围内。

压力外推可能是误差偏大的影响因素，但现有证据不能证明因果关系。本核查未检查八个因果侧状态输入，未读取场数组，也未训练模型。由于最差工况是依据已保存的 OOF 误差确定的，这一关联属于事后分析，不能据同一折分宣称调参效果。输入范围核查的紧凑证据见[协议](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/protocol.json)、[摘要](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/summary.json)、[训练角色元数据包](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/training_role_case_metadata.json)和[核验记录](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/verification.json)。在仓库根目录运行以下命令可回放核验：

```powershell
python -m examples.audit_fno2d_parameter2_input_range --verify-only
```

### 解释边界

带符号误差显示出依阶段变化的时间漂移：两个 SMA 阶段的误差方向相反，HTF 则在入口后早段误差很大、随后大幅衰减。这只是一个留出 Parameter 2 工况的描述性模式，尚不能判断原因来自 FNO2D 架构、训练目标、输入特征，还是该工况本身的响应特征。六个 Parameter 2 工况不足以推断对未见参数集的迁移能力。本次分析没有用于调参或模型筛选；FNO2D 仍作为研究候选，不晋级为默认模型。

### 审计与回放

本诊断核对了 72 个存档预测文件：18 个 FNO2D 文件及三个匹配神经基线的 54 个文件，共含 888 条对齐的 OOF 阶段记录，每条记录都包含两个通道。核对内容包括冻结折分、工况与参数组标签、模型间目标场一致性，以及有限值的 2 × 50 × 101 场数组。两个源研究使用相同的归档数据内容哈希。本诊断仅读取保存的预测文件和紧凑派生数据包，没有读取 HDF5 场数据、校准/测试场，也没有调用物理求解器或重新训练模型。

紧凑数据包、协议、重新计算的摘要、核验记录和绘图位于 `evidence/local_studies/fno2d_parameter2_localization_20261202_r4/`。在仓库根目录回放已保存诊断：

```powershell
python -m examples.analyze_fno2d_parameter2_localization --verify-only
```

这是对训练角色 OOF 结果的事后误差定位，不是独立测试。后续任何纠正训练都必须使用另行冻结的验证协议；不能再次使用这六个 OOF 结果来宣称调参后取得改进。
