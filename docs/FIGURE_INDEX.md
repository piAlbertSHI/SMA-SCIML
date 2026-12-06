# Figure index / 图表索引

Figures are generated from recorded numerical arrays. The operator comparison includes the architecture, autonomous field animation and both three-cycle test cases; the statistical gallery covers the reference studies.

图表由记录的数值数组生成。算子对照包含架构、自主场动画及两个三循环工况，统计图集覆盖各参考方法研究。

| Homepage asset / 首页素材 | Files / 文件 | Source and scope / 来源与范围 |
|---|---|---|
| Hierarchical architecture / 分层架构 | [PNG](../assets/showcase/architecture.png), [SVG](../assets/showcase/architecture.svg) | Implemented HRO code, actual parameters and formal training status / 代码、实际参数及正式训练状态 |
| Three-cycle comparison / 三循环对照 | [GIF](../assets/showcase/multicycle_comparison.gif) | Reference, Residual MLP + DeepONet, trained HRO and absolute errors; fixed Parameter 1 case, first preset seeds / 固定 Parameter 1 工况及预定首种子 |
| Parameter 1 / 参数 1 | [PNG](../assets/showcase/field_atlas_1.png), [SVG](../assets/showcase/field_atlas_1.svg) | All six exchange segments with shared scales / 六段换热，两类模型共用色标 |
| Parameter 2 / 参数 2 | [PNG](../assets/showcase/field_atlas_2.png), [SVG](../assets/showcase/field_atlas_2.svg) | Second three-cycle test case, same seed rule / 第二三循环测试工况，同一种子规则 |
| Offline explorer / 离线交互 | [HTML](../assets/showcase/explorer.html) | Trained HRO fields rounded to4decimals; mock-DOM checked, real-browser QA pending / HRO四位小数场，模拟逻辑已检查、真实浏览器待验收 |
| Error-scaled thermal response / 误差收缩热响应 | [PNG](../assets/sma_risk_limited_readout/architecture.png), [SVG](../assets/sma_risk_limited_readout/architecture.svg) | Frozen HRO and added mean readout / 冻结主干与新增均温读出 |
| Heat-rejection stage SMA fields / 放热阶段 SMA 场 | [PNG](../assets/sma_risk_limited_readout/four_segments.png), [SVG](../assets/sma_risk_limited_readout/four_segments.svg) | Four target segments, three fixed seeds, native grid / 四个目标换热段，三固定种子，原生网格 |

[Formal gallery generator / 正式结果展示生成器](../examples/field_showcase.py) · [Source manifest / 素材清单](../assets/showcase/manifest.json)

| # | Question / 展示问题 | Figure / 图片 | Editable / 可编辑 | Numerical source / 数值来源 |
|---|---|---|---|---|
| 01 | Cycle-performance accuracy / 性能预测 | [PNG](../assets/scalar_benchmarks.png) | — | [metrics: scalar](../data/metrics.json) |
| 02 | Autonomous state dynamics / 自主状态推进 | [PNG](../assets/research_v1/state_dynamics.png) | [SVG](../assets/research_v1/state_dynamics.svg) | [metrics: boundary](../data/metrics.json) |
| 03 | Neural vs low-rank field models / 神经与低秩场模型 | [PNG](../assets/operator_comparison.png) | — | [metrics: operator](../data/metrics.json) |
| 04 | Field prediction and error patterns / 温度场与误差分布 | [PNG](../assets/field_replay.png) | — | [replay summary](../assets/demo_summary.json) |
| 05 | Directional-memory transfer / 方向记忆传递 | [PNG](../assets/memory_repair.png) | — | [metrics: memory](../data/metrics.json) |
| 06 | Stage input and hard-IC ablations / 阶段输入与硬初值消融 | [PNG](../assets/research_v1/operator_ablations.png) | [SVG](../assets/research_v1/operator_ablations.svg) | [metrics: operator](../data/metrics.json) |
| 07 | Manufactured diffusion inverse problem / 制造扩散反演 | [PNG](../assets/research_v1/pinn_inverse.png) | [SVG](../assets/research_v1/pinn_inverse.svg) | [PINN summary](../evidence/archive/wp5-pinn-r1/summary.json) |
| 08 | Local thermal identification / 局部热响应识别 | [PNG](../assets/research_v1/local_thermal.png) | [SVG](../assets/research_v1/local_thermal.svg) | [local summary](../evidence/archive/wp5-local-thermal-r2/summary.json) |
| 09 | Calibrated uncertainty intervals / 校准区间 | [PNG](../assets/research_v1/uncertainty_intervals.png) | [SVG](../assets/research_v1/uncertainty_intervals.svg) | [UQ summary](../evidence/archive/wp6-uq-r1/uq_report.json) |
| 10 | Geometry/material/protocol shifts / 几何、材料与协议变化 | [PNG](../assets/research_v1/ood_generalization.png) | [SVG](../assets/research_v1/ood_generalization.svg) | [OOD aggregate](../evidence/archive/ood-audit-r1/aggregate.json) |
| 11 | Physics-loss contributions / 物理损失贡献 | [PNG](../assets/research_v1/physics_ablation.png) | [SVG](../assets/research_v1/physics_ablation.svg) | [physics ablation](../evidence/archive/staged-physics-r1/summary.json) |
| 12 | Historical multicycle rollouts / 历史多循环推演 | [PNG](../assets/research_v1/historical_rollout.png) | [SVG](../assets/research_v1/historical_rollout.svg) | [historical fields](../evidence/archive/historical-fields-r1/summary.json) |
| 13 | Diversity-aware acquisition / 多样性选样 | [PNG](../assets/research_v1/diversity_acquisition.png) | [SVG](../assets/research_v1/diversity_acquisition.svg) | [experiment](../evidence/experiments/acquisition_diversity_v1/summary.json) |
| 14 | Design candidate trade-offs / 设计权衡 | [PNG](../assets/design_tradeoff.png) | — | [candidate verification](../evidence/archive/wp6-design-r1/candidate_verification.json) |
| 15 | Multi-step horizon comparison / 多步训练逐循环对照 | [PNG](../assets/multicycle_v1/multicycle_horizons.png) | [SVG](../assets/multicycle_v1/multicycle_horizons.svg) | [three-seed summary](../evidence/experiments/multicycle_multistep_v1/summary.json) |
| 16 | Training fit and all third-cycle blocks / 训练拟合与第三循环全状态 | [PNG](../assets/multicycle_v1/multicycle_diagnosis.png) | [SVG](../assets/multicycle_v1/multicycle_diagnosis.svg) | [derived metrics](../assets/multicycle_v1/derived_metrics.json) |
| 17 | Both third-cycle cases and all seeds / 两个工况与全部种子 | [PNG](../assets/multicycle_v1/multicycle_cases.png) | [SVG](../assets/multicycle_v1/multicycle_cases.svg) | [protocol and individual reports](MULTICYCLE_MULTISTEP.md) |
| 18 | Paired solver-version temperature fields / 同工况跨版本温度场 | [PNG](../assets/loading_field_study/cooling_version_difference.png) | — | [54-pair audit / 54 对核验](../evidence/local_studies/solver_version_pairs_20261121/summary.json) |
| 19 | Loading fields and operator error maps / 加载场与算子误差分布 | [PNG](../assets/loading_field_study/loading_benchmark_fields.png) | — | [Fixed loading benchmark / 固定加载基准](LOADING_FIELD_STUDY.md) |
| 20 | Phase violations and transformation-front error / 相分数越界与相变前沿误差 | [PNG](../evidence/local_studies/loading_phase_bounds_20261121/phase_front_diagnostics.png) | — | [Phase diagnostics / 相分数诊断](LOADING_PHASE_CONSTRAINTS.md) |
| 21 | Parameter 2 saturation-arrival errors and missed radii / Parameter 2 近饱和到达误差与漏判半径 | [PNG](../evidence/local_studies/parameter_group_figure_label_refresh_20261201_r1/parameter2_weighted_arrival.png) | — | [Weighted phase study / 加权相分数研究](LOADING_PHASE_CONSTRAINTS.md) |
| 22 | Parameter 2 central-side saturation-arrival correction / Parameter 2 中心侧近饱和到达修正 | [PNG](../evidence/local_studies/parameter_group_figure_label_refresh_20261201_r1/parameter2_central_arrival.png) | — | [Central phase study / 中心侧相分数研究](LOADING_PHASE_CONSTRAINTS.md) |
| 23 | HTF objective trade-off map / HTF 目标取舍图 | [PNG](../assets/research_v1/hro_htf_gradient_tradeoff_heatmap.png) | [SVG](../assets/research_v1/hro_htf_gradient_tradeoff_heatmap.svg) | [Gradient localization / 梯度定位](HRO_COOLING_STAGE_HTF_GRADIENT_LOCALIZATION.md), [manifest](../assets/research_v1/hro_htf_gradient_tradeoff_heatmap_manifest.json) |
| 24 | Parameter-specific cooling stage SMA adapter maps / 参数专属冷却阶段 SMA 适配器误差图 | [Parameter 1 PNG](../assets/research_v1/parameter1_cooling_stage_sma_adapter_error_map.png), [Parameter 2 PNG](../assets/research_v1/parameter2_cooling_stage_sma_adapter_error_map.png) | — | [Adapter report / 适配器报告](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md), [Parameter 1 summary](../evidence/local_studies/hro_parameter1_stage4_sma_distilled_adapter_20261130_r1/summary.json), [Parameter 2 summary](../evidence/local_studies/hro_parameter2_stage4_sma_distilled_adapter_20261130_r1/summary.json) |
| 25 | Joint Parameter 1/Parameter 2 cooling stage SMA improvement / Parameter 1/Parameter 2 联合冷却阶段 SMA 改善 | [PNG](../assets/research_v1/parameter_joint_cooling_stage_sma_adapter_error_map.png) | — | [Joint evidence](../evidence/local_studies/hro_parameter_joint_stage4_sma_adapter_20261130_r3/summary.json), [Adapter report / 适配器报告](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md) |
| 26 | Joint Parameter 1/Parameter 2 Cycle 3 cooling-stage error map / Parameter 1/Parameter 2 第三循环·冷却阶段误差图 | [PNG](../assets/research_v1/parameter_joint_three_cycle_error_map.png) | — | [Three-cycle audit](../evidence/local_studies/hro_parameter_joint_three_cycle_audit_20261130_r3/summary.json), [Adapter report / 适配器报告](HRO_PARAMETER_LABELING_AND_SMA_ADAPTER_20261130.md) |
| 27 | Cycle 2 cooling-stage HTF error change by parameter group / 按参数组展示第二循环冷却阶段 HTF 误差变化 | [PNG](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/diagnostics/c2s4_htf_error_change.png) | — | [Cycle-routed audit](../evidence/local_studies/hro_parameter_time_gate_head_bank_20261130_r1/cycle_routed_audit.json), [HTF readout report / HTF 读出报告](HRO_PARAMETER_TIME_GATE_HEAD_BANK_20261130.md) |
| 28 | Corrected Parameter 1/Parameter 2 SMA regression maps / 修正的 Parameter 1/Parameter 2 SMA 退步时空图 | [PNG](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/failure_maps_corrected.png) | — | [Render repair record](../evidence/local_studies/hro_parameter_sma_failure_maps_20261201_r1/render_repair.json), [Parameter-set audit / 参数组审计](HRO_PARAMETER_SET_READOUT_AUDIT_20261201.md) |
| 29 | Case-grouped operator comparison / 按工况分组的算子对照 | [PNG](../assets/research_v1/operator_case_grouped_parity_20261201_r2.png) | — | [Bilingual report / 双语报告](OPERATOR_CASE_GROUPED_PARITY_20261201.md), [metrics summary / 指标汇总](../evidence/local_studies/operator_case_grouped_parity_20261201_r2/summary.json) |
| 30 | Input-scale-matched FNO2D comparison / 输入尺度匹配后的 FNO2D 对照 | [PNG](../assets/research_v1/operator_case_grouped_fno2d_normalized_20261201_r1.png) | — | [Bilingual report / 双语报告](OPERATOR_CASE_GROUPED_PARITY_20261201.md), [normalized FNO2D summary / 标准化 FNO2D 汇总](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/summary.json) |
| Animation / 动画 | Cooling stage temperature evolution / 冷却阶段温度演化 | [GIF](../assets/temperature_evolution.gif) | — | [replay summary](../assets/demo_summary.json) |

The original three-strategy acquisition plot remains available as [historical comparison](../assets/active_learning.png). The six-target plot includes all four strategies, so results are not selected only for favorable targets.

原三策略主动选样图保留为[历史对照](../assets/active_learning.png)；六目标图包含四种策略，完整展示各目标的得失。

For slides, use the SVG exports when possible and retain the dataset, baseline and uncertainty definitions in the caption. Manufacturing problems, current63 simulations and the independent historical profile are separate evidence sources.

制作幻灯片时优先使用 SVG，保留数据范围、基线与不确定性含义。制造问题、当前 63 例和独立历史版本属于不同证据来源。

[Figure generator / 绘图代码](../examples/research_gallery.py) · [Input/output hashes and scopes / 输入输出哈希与范围](../assets/research_v1/gallery_manifest.json)

[Multi-cycle figure generator / 多循环绘图代码](../examples/multicycle_gallery.py) · [Multi-cycle input/output hashes / 多循环输入输出哈希](../assets/multicycle_v1/gallery_manifest.json)
