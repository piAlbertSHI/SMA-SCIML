# Project readiness matrix / 项目就绪矩阵

This matrix is the current strict review of WP0–WP6. A work package is marked complete only when its stated evidence and scope are both satisfied. Open boundaries remain explicit.

本矩阵是当前对 WP0–WP6 的严格审查。只有证据和范围同时满足时，工作包才标记为完成。开放边界继续显式保留。

The latest cross-work-package reconciliation is [readiness.json](../evidence/local_studies/project_readiness_20261125_r43/readiness.json). It combines the current WP2 scalar-export, failure-label reconciliation, valid-subset training comparison, failure-risk OOF diagnostic and fixed high-recall threshold diagnostic, WP3 restart, horizon, three-seed six-cycle and 12-cycle ensemble stability, HRO source-label validity, bidirectional material-transfer audit, explicit material-context architecture screen and zero-initialized material-residual repair screen, WP4 operator, stage-residual scale screen, coordinate-grid transfer diagnostic, observed-entry Graph/FNO2D material stratification, late-time profile re-screen, material-balanced repair screen, decoder-only phase-context screen, time-gated HTF residual screen and its preliminary single-seed post-selection replay, WP5 interval and local thermal held-tail audit, WP6 risk, valid-only conformal interval diagnostic, HRO ensemble uncertainty diagnostic, HRO conformal follow-up, current hook-to-export energy semantic audit, observed energy readout, HTF propagation diagnostic, SMA late-time post-selection audit, local Microsoft Edge showcase render smoke and the current private-release record without changing visibility or adding solver calls.

最新的跨工作包汇总见 [readiness.json](../evidence/local_studies/project_readiness_20261125_r43/readiness.json)。该汇总整合当前 WP2 标量导出、失败标签对账、有效子集训练对比、失败风险 OOF 诊断和固定高召回阈值诊断、WP3 重启、长时、三种子六循环与 12 循环集成稳定性、HRO 源标签有效性、双向材料迁移审计、显式材料条件架构筛选和零初始化材料残差修复筛选、WP4 算子、分阶段残差幅度筛选、坐标网格迁移诊断、入口观测 Graph/FNO2D 材料分层审计、后期时间权重复筛、材料平衡修复筛选、只作用于解码器的相分数条件筛选、时间门控 HTF 残差筛选及其单种子选择后回放、WP5 区间与局部热响应尾段审计、WP6 风险、有效子集 conformal 区间诊断、HRO 集成不确定性诊断和 HRO conformal 后续诊断、当前 hook 到 exporter 的能量语义审计、观测能量读出、HTF 传播诊断、SMA 后期时间选择后审计、本地 Microsoft Edge showcase smoke 渲染和当前私有发布记录，不改变可见性，也不新增求解器调用。

The latest machine-readable WP2–WP4 reconciliation is [readiness.json](../evidence/local_studies/wp2_wp4_readiness_20261124_r9/readiness.json). It includes the explicit WP2 label-join, WP3 transition, six-cycle and runtime-restart, and HTF stage-profile audits and records zero fresh solver calls.

最新的 WP2–WP4 机器可读汇总见 [readiness.json](../evidence/local_studies/wp2_wp4_readiness_20261124_r9/readiness.json)。该汇总包含 WP2 标签关联、WP3 转移、六循环稳定性和运行时重启、HTF 阶段权重审计，且记录新的物理求解器调用为零。

| Work package / 工作包 | Status / 状态 | Evidence / 证据 | Blocking open items / 阻塞性未完成项 |
|---|---|---|---|
| WP0 physics baseline / 物理基线 | Evidence complete, deployment open / 证据完成，部署开放 | Frozen implementation and request hashes | Future data must bind physical version, output contract and environment |
| WP1 data and splits / 数据与切分 | Curated historical corpus and coverage audit complete / 历史归档与覆盖审计完成 | 63-case corpus, 54 matched conditions, 200 loading cases, 12 multi-cycle cases and coverage audit | Independent long-cycle, material, grid and geometry coverage |
| WP2 scalar reliability / 标量可靠性 | Static, full-cycle, scalar-to-export, failure-label reconciliation and leakage-safe failure-risk diagnostics complete, reliability boundary open / 静态、完整循环、标量到导出、失败标签对账和无泄漏失败风险诊断完成，可靠性边界开放 | Static scalar audit, 256-row physical-design join, separate 14-row solver-validation inventory, 63-case full-cycle contract audit, 63-case HDF5 export join, reconciled 54/9 labels and five-fold OOF risk diagnostic | Independent failure labels, calibration with both classes, independent energy semantics and new-design confirmation absent |
| WP3 hybrid state / 混合状态 | Research checkpoint, explicit transition, six-cycle and 12-cycle model-only stability, runtime restart, HRO source-label, bidirectional material-transfer, explicit material-context and residual-adapter audits complete, physical contract open / 研究检查点、显式转移、六循环和 12 循环模型内稳定性、运行时重启、HRO 源标签、双向材料迁移、显式材料条件和残差适配器审计完成，物理契约开放 | 515-state HRO, 118 explicit transitions, exact stage-pair checks, finite 12-cycle model-only rollout, persisted 256-dimensional hidden-state replay, 12-case source-validity join, six material-transfer fits, case decomposition and two material-context screens | Independent long-cycle truth, independent material/grid truth, physical storage ownership, physical stage semantics and completed physical restart manifest |
| WP4 operators / 时空算子 | Existing-data benchmark, protected research checkpoint, FNO2D/POD same-split audit, graph-operator confirmation, observed-entry material stratification, HTF stage-profile negative branch, late-time re-screen, material-balanced repair screen and fluid-separated HRO ensemble checkpoint complete / 现有数据基准、状态保护研究检查点、FNO2D/POD 同划分审计、图算子确认、入口观测材料分层、HTF 阶段权重负面分支、后期时间权重复筛、材料平衡修复筛选和流体分离 HRO 集成检查点完成 | POD/Ridge, MLP, DeepONet, spatial Fourier, HRO, PathGraphSpaceTimeOperator, temporal-profile confirmation, observed-entry Graph/FNO2D material audit, late-time profile re-screen, material-balanced repair screen, fluid-head ensemble, material-stratified ensemble audit, stage-weight loss contract, three HTF screens and regular-grid FNO2D comparison | Frozen selection protocol, FNO2D/graph unseen-material and independent-grid transfer, DeepONet/spatial-Fourier parity on this corpus, heterogeneous material trade-off and energy closure |
| WP5 inverse problems / 参数反演 | Controlled demonstrations and descriptive manufactured identifiability audit complete, SMA calibration open / 受控演示与制造方程描述性可辨识审计完成，SMA 标定开放 | Manufactured diffusion PINN, common-coefficient residual audit, local ODE identification, fixed-seed noise/position study and 60-fit q05/q50/q95 interval study | SMA-specific noise/observation validation, statistical calibration, full SMA parameter calibration and held-tail stability |
| WP6 UQ and acquisition / 不确定性与选样 | Offline studies, conservative acceptance audit and HRO conformal follow-up complete, deployment open / 离线研究、保守接受审计和 HRO conformal 后续诊断完成，部署开放 | Ensemble uncertainty, cross-material descriptive calibration, valid-only conformal diagnostic, two-case HRO conformal interval diagnostic, explicit rejection gate and acquisition comparisons | Independent calibration, unseen-material/geometric uncertainty, energy contract, engineering limits and new-design solver confirmation |

## Current default decisions / 当前默认决策

- Public all-channel benchmark default remains the protected-state reference.
- `protected_state_sma_late_small` is retained as a specialized SMA-late research checkpoint.
- `fluid_separated_balanced` is retained as a three-member HRO field-ensemble research checkpoint. The public all-channel benchmark remains the protected-state reference.
- No autonomous field-to-COP claim is allowed.
- No unseen-material, independent-grid or experimental-validity claim is allowed.
- No new physical simulation has been used in the current continuation.

- 公共全通道基准默认继续使用状态保护参考。
- `protected_state_sma_late_small` 保留为 SMA 后段专项研究检查点。
- `fluid_separated_balanced` 保留为三成员 HRO 场集成研究检查点。公共全通道基准继续使用状态保护参考。
- 不允许自主场到 COP 结论。
- 不允许未见材料、独立网格或实验有效性结论。
- 当前续作没有运行新的物理仿真。

## Priority order / 优先级

1. Validate the fluid-separated ensemble on independent material and grid coverage while continuing the HTF state-to-field propagation diagnosis.
2. Bind the archived energy channels to explicit flow, port, storage and closure semantics without changing the temperature-only HRO input contract.
3. Add independent material and grid coverage.
4. Bind failure events to scalar cases and evaluate failure-label reliability.
5. Extend WP5 and WP6 only after their independent validation boundaries are declared.
