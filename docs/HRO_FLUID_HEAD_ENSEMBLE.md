# HRO fluid-separated field ensemble / HRO 流体分离场集成

The fluid-separated HRO ensemble is a research checkpoint for reducing the late HTF plateau while preserving the SMA path. It keeps the explicit 515-dimensional state transition, latent GRU memory and coordinate field decoder. The decoder retains the shared two-channel output for SMA and adds one independent fluid-temperature head. Three independently initialized checkpoints are averaged at inference, and member standard deviation is returned as a dispersion diagnostic.

流体分离 HRO 集成是用于降低 HTF 后段平台误差、同时保留 SMA 路径的研究检查点。它保留 515 维显式状态转移、潜在 GRU 记忆和坐标场解码器。解码器保留 SMA 的共享双通道输出，并为流体温度增加一个独立输出头。推理时对三个独立初始化的检查点取均值，同时返回成员标准差作为离散度诊断。

## Architecture / 架构

| Component / 模块 | Configuration / 配置 |
|---|---|
| State backbone / 状态主干 | HRO with dual spatial encoders, latent cross-attention, GRU256 and five FiLM transition heads |
| Field decoder / 场解码器 | Exact stage-entry construction, shared SMA output path and an independent fluid-temperature head |
| Ensemble / 集成 | Three fixed-seed checkpoints, arithmetic mean for prediction, sample standard deviation for dispersion |
| Training / 训练 | Existing 6/2 internal split, 120 updates per seed, AdamW, lr 3e-4, batch size 2 |
| Solver calls / 求解器调用 | Zero |

The fluid head is a decoder-only change. It does not feed decoded fields back into the explicit state and does not add a physical PDE or energy residual. The ensemble is therefore a temperature state–field research result, not an autonomous COP model.

流体头只改变场解码器。解码场不会回写显式状态，也没有增加物理 PDE 或能量残差。因此该集成是温度状态—场研究结果，不能作为自主 COP 模型。

## Results / 结果

The comparison uses the same internal validation split and the same four-case sealed historical test cohort. The fluid-separated candidate was fixed by the internal gate before the sealed test audit.

对照使用相同的内部验证划分和相同的四个封存历史测试工况。流体分离候选在打开封存测试前已由内部门禁固定。

| Metric / 指标 | Protected-state control / 状态保护对照 | Fluid-separated ensemble / 流体分离集成 | Change / 变化 |
|---|---:|---:|---:|
| Internal combined future-field RMSE / 内部合并后续场 RMSE | 0.838 K | **0.789 K** | **−5.9%** |
| Internal late SMA RMSE / 内部后段 SMA RMSE | 0.996 K | **0.888 K** | **−10.9%** |
| Sealed Cycle 3 · Cooling stage SMA field RMSE / 封存第三循环·冷却阶段 SMA 场 RMSE | 1.609 K | **1.563 K** | **−2.9%** |
| Sealed Cycle 3 · Cooling stage HTF field RMSE / 封存第三循环·冷却阶段 HTF 场 RMSE | 0.873 K | **0.852 K** | **−2.4%** |
| Sealed Cycle 3 · Cooling stage SMA state RMSE / 封存第三循环·冷却阶段 SMA 状态 RMSE | 1.195 K | **1.159 K** | **−3.0%** |
| Sealed Cycle 3 · Cooling stage HTF4 state RMSE / 封存第三循环·冷却阶段 HTF4 状态 RMSE | 0.402 K | **0.370 K** | **−8.0%** |

The internal gate records maximum state-block regression of **1.10%**, no entry-field regression and no material-wise future-field regression. The three-member internal dispersion is **0.335 K** for future SMA fields and **0.201 K** for future HTF fields. These values describe member disagreement and are not calibrated predictive intervals.

内部门禁记录的最大状态块退步为 **1.10%**，入口场没有退步，按材料拆分的后续场也没有退步。三成员内部离散度为后续 SMA 场 **0.335 K**、后续 HTF 场 **0.201 K**。这些数值表示成员分歧，不能当作经过校准的预测区间。

## Material-stratified result / 分材料结果

The fixed third-cycle audit contains one Parameter 1 and one Parameter 2 case. The aggregate improvement is heterogeneous. Parameter 1 gains in HTF field and state error while its SMA field error rises slightly. Parameter 2 gains in SMA field and state error while its HTF field changes only marginally. This is a material-conditioned diagnostic, not unseen-material transfer.

固定第三循环审计各包含一个 Parameter 1 和一个 Parameter 2 工况。总体改善具有材料差异。Parameter 1 的 HTF 场和状态误差改善，但 SMA 场误差略升；Parameter 2 的 SMA 场和状态误差改善，HTF 场变化很小。这是材料条件诊断，不是未见材料迁移验证。

| Material / 材料 | Metric / 指标 | Control / 对照 | Fluid-separated ensemble / 流体分离集成 |
|---|---|---:|---:|
| Parameter 1 | Cycle 3 · Cooling stage SMA field RMSE / SMA 场 RMSE | 1.386 K | 1.418 K |
| Parameter 1 | Cycle 3 · Cooling stage HTF field RMSE / HTF 场 RMSE | 0.614 K | **0.537 K** |
| Parameter 2 | Cycle 3 · Cooling stage SMA field RMSE / SMA 场 RMSE | 1.805 K | **1.696 K** |
| Parameter 2 | Cycle 3 · Cooling stage HTF field RMSE / HTF 场 RMSE | 1.071 K | 1.078 K |

The material-stratified machine-readable audit is [available here](../evidence/local_studies/hro_fluid_head_ensemble_materials_20261125_r1/summary.json).

分材料机器可读审计见[此处](../evidence/local_studies/hro_fluid_head_ensemble_materials_20261125_r1/summary.json)。

## Evidence boundary / 证据边界

- [Ensemble audit summary / 集成审计摘要](../evidence/local_studies/hro_fluid_head_ensemble_audit_20261124_r1/summary.json)
- [Three-seed confirmation / 三种子确认](../evidence/experiments/hro_fluid_head_confirmation_20261124/summary.json)
- [Sealed post-selection audit / 封存选择后审计](../evidence/local_studies/hro_fluid_head_postselection_20261124/summary.json)

The result uses existing historical data and does not establish unseen-material, independent-grid, experimental or complete energy-closure validity. The public all-channel benchmark remains the protected-state reference until those boundaries are closed.

该结果使用现有历史数据，不能证明未见材料、独立网格、实验有效性或完整能量闭合。公共全通道基准在这些边界完成前继续使用状态保护参考。
