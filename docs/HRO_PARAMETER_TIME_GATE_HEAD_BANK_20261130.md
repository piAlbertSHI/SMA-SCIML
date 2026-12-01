# Cycle-routed, time-gated HTF readout / 循环路由时间门控 HTF 读出

## Purpose / 目的

The stage-4 HTF residual head is trained against the second-cycle stage-4 field. Applying that head to the first cycle as well mixed two different prediction regimes and obscured the target-cycle result. The routed readout keeps the first cycle on the reference path and activates a Parameter-specific HTF head from cycle 2 onward.

阶段 4 HTF 残差头以第二循环阶段 4 的温度场为训练目标。若同时将该头用于第一循环，会混合两个不同的预测阶段，掩盖目标循环的效果。循环路由读出保留第一循环参考路径，并从第二循环起按 Parameter 条件选择 HTF 专家头。

## Architecture / 架构

The HRO state transition, recurrent memory, encoders, attention layers and shared coordinate decoder remain frozen. Each current parameter condition has a zero-initialized HTF residual MLP with scale 0.25. The correction is time gated by normalized time squared, so it is exactly zero at field entry. At inference, [ParameterRoutedHRO](../SciML/models/v13/parameter_routed_hro.py) selects the HTF head by its display label and substitutes only the stage-4 HTF channel from cycle 2 onward. The joint SMA reference supplies the states, SMA fields, cycle-1 fields and stage-2 fields.

HRO 状态转移、循环记忆、编码器、注意力层及共享坐标解码器均被冻结。当前每个参数条件各有一个零初始化 HTF 残差 MLP，残差缩放为 0.25，并乘以归一化时间的平方，因此场入口处修正严格为零。推理时，[ParameterRoutedHRO](../SciML/models/v13/parameter_routed_hro.py) 根据展示标签选择 HTF 头，只替换第二循环及以后阶段 4 的 HTF 通道。状态、SMA 场、第一循环场及阶段 2 场均来自联合 SMA 参考模型。

```mermaid
flowchart LR
    A[HRO state and memory<br/>frozen] --> B[Joint SMA reference]
    B --> C[States, SMA and protected HTF outputs]
    D[Parameter label] --> E[Parameter 1 or Parameter 2 HTF head]
    E --> F[Time gate: (t/T)^2]
    F --> G[Stage-4 HTF from cycle 2 onward]
    B --> G
```

This is a routed pair of readout checkpoints, not a single consolidated deployment checkpoint. The saved states remain identical across branches; the adapter changes only the selected field readout.

这是由参考模型和适配器检查点组成的路由读出方案，尚非单一的部署检查点。各分支的状态预测保持一致，适配器只改变指定温度场读出。

## Internal validation / 内部验证

The screen used the fixed six-case fit split, with three cases per Parameter label, and two internal validation cases, with one case per label. It trained a shared comparison head and two parameter-specific heads for 120 updates each, across three seeds. The 9 branch fits took 625 seconds in total. It used existing data only, made zero physical-solver calls and read no historical test cases.

筛选使用固定的 6 个训练工况，每个 Parameter 标签 3 个，并使用 2 个内部验证工况，每个标签 1 个。实验比较了一个共享头和两个参数专属头，每支训练 120 次更新、三个随机种子，共 9 支；训练总用时 625 秒。仅使用现有数据，未调用物理求解器，也未读取历史测试工况。

| Validation condition (three-seed pooled) / 验证条件（三种子合并） | Cycle-2 stage-4 HTF late RMSE, reference → routed / 第二循环阶段 4 后段 HTF RMSE，参考 → 路由 | Full-field RMSE, reference → routed / 全场 RMSE，参考 → 路由 | Early outer-radius RMSE change / 早段外侧半径 RMSE 变化 |
|---|---:|---:|---:|
| Parameter 1 | 0.174 → 0.103 K (−40.8%) | 0.444 → 0.429 K (−3.4%) | +0.1% |
| Parameter 2 | 0.326 → 0.225 K (−31.0%) | 0.827 → 0.807 K (−2.5%) | −0.2% |

These pooled RMSEs are computed from the cycle-routed audit, which applies each adapter only to cycle 2 stage 4. Late HTF RMSE decreased in each of the three seeds for both parameter groups. The maximum absolute differences were zero for state outputs, SMA fields, stage-2 HTF fields and cycle-1 stage-4 HTF fields. The largest field-entry HTF difference was 1.14×10⁻¹³ K, below the 10⁻¹² K replay tolerance. The routed candidate passed this predefined internal screen and remains unpromoted.

表中的 RMSE 根据循环路由审计计算，适配器只作用于第二循环阶段 4。两个参数组的后段 HTF RMSE 均在三个种子上下降。状态、SMA 场、阶段 2 HTF 场和第一循环阶段 4 HTF 场的最大绝对差均为零。场入口 HTF 的最大差为 1.14×10⁻¹³ K，小于 10⁻¹² K 的回放容差。路由候选通过本次预设的内部筛选门，但尚未晋级。

![Cycle-2 stage-4 HTF absolute-error change by radius and time. Blue indicates lower error than the joint SMA reference.](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/diagnostics/c2s4_htf_error_change.png)

The figure shows the three-seed mean change in pointwise absolute error for the one internal validation case in each group. Negative values indicate improvement. The validation cases were used in model selection; the map is not independent evidence.

图中显示每个参数组唯一内部验证工况的逐点绝对误差变化（三种子平均）；负值代表误差下降。这些验证工况参与了模型筛选，因此该图不构成独立验证证据。

## Evidence boundary and next data / 证据边界与后续数据

This head-bank study uses two display labels, **Parameter 1** and **Parameter 2**, for the categorical conditioning groups in its fixed HRO cohort. The labels identify groups; they do not mean that the model has identified two scalar values or learned interpolation between unseen settings. The broader project archive contains additional configurations, so this two-label screen does not imply that only two physical configurations exist.

本次 head-bank 筛选在固定 HRO 队列中使用 **Parameter 1** 和 **Parameter 2** 两个展示标签，表示两个类别条件组。这些标签代表分组，不表示模型识别了两个标量值，也不表示模型能够在未见设置之间插值。项目归档还含有其他工况配置，因此本次两标签筛选不代表项目中只有两种物理工况。

For a larger study, add **Parameter 3** and later labels only for explicitly defined groups with matching, compatible trajectories. The separately archived 63-case single-cycle field cohort spans five geometry pairs, 62 pressure levels, 62 flush-ratio levels and three exchange durations. It carries a different physics implementation fingerprint from the multicycle HRO cohort and contains no repeated-cycle trajectories. The existing paired archive study also shows that solver-archive changes can affect cooling-exchange fields. These data are promising for a separate condition-coverage or transfer study, but they should not be mixed directly into this multicycle training set before a cohort-specific compatibility audit. For many continuously varying designs, conditioning the readout on the recorded physical inputs is more appropriate than fitting one expert head for each individual value.

若扩展研究，可为有明确定义且具备匹配兼容轨迹的工况组增加 **Parameter 3** 等标签。另一个已归档的 63 例单循环温度场队列覆盖 5 种几何组合、62 个压力水平、62 个冲洗比水平和 3 种换热时长。它与多循环 HRO 队列的物理实现指纹不同，也不含重复循环轨迹。项目已有的配对归档研究还显示，求解器归档变化会影响冷却换热场。因此，这批数据适合单独开展工况覆盖或迁移研究；在完成针对这两个队列的兼容性审计前，不应直接混入多循环训练集。对于大量连续变化的设计，更适合依据已记录的物理输入对读出头做条件化，而不是每个取值单独训练一个专家头。详见[配对归档审计](LOADING_FIELD_STUDY.md)。

The validation contains only one case per group and covers two cycles. The historical test split was previously opened by a separate audit and was excluded here. Third-cycle performance, unseen-material or unseen-parameter transfer, independent-grid validation, and experimental/FE agreement remain unverified. The composed route is retained as a local research candidate; it does not replace the current default or authorize a performance or COP claim.

每个参数组只有一个验证工况，且本次只核验到两个循环。历史测试集曾被另一项审计打开，本实验将其排除。第三循环表现、未见材料或参数迁移、独立网格验证以及实验/FE 一致性均尚未验证。该组合路由仅保留为本地研究候选，不替换当前默认模型，也不支持性能或 COP 结论。

The replay-verifiable record is [`cycle_routed_audit.json`](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/cycle_routed_audit.json). The full training and checkpoint manifest is in [`summary.json`](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/summary.json). The overall Parameter naming and SMA adapter decision is documented in [HRO parameter labeling and SMA adapter](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md).

可回放审计记录见 [`cycle_routed_audit.json`](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/cycle_routed_audit.json)，训练和检查点清单见 [`summary.json`](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/summary.json)。Parameter 命名和 SMA 适配器的总体边界见[说明文件](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md)。
