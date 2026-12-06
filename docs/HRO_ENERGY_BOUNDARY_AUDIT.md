# HRO energy boundary audit / HRO 能量边界审计

The project has two related data contracts. The archived 63-case HDF5 contains exchange trajectories and stored performance terms. The compact HRO snapshots contain 515-dimensional states, nine controls and two-channel temperature fields. The predictor was trained and evaluated from the compact snapshots, so the archived energy channels are audit evidence rather than model inputs.

项目包含两个相关的数据契约。63 工况归档 HDF5 包含换热轨迹和已存储的性能项，紧凑 HRO 快照包含 515 维状态、9 个控制量和双通道温度场。预测器使用紧凑快照训练和评估，因此归档能量通道属于审计证据，尚未成为模型输入。

## Archived evidence / 归档证据

- `v12-learning-existing63-20260910` contains 63 cases and 63 first cycles. Every cycle has heat-rejection stage and cooling stage exchange records.
- Each exchange stage contains 50-point local time, realized mass-flow and pressure-command trajectories, inlet and outlet HTF temperatures, and a `50 × 101` internal HTF temperature field.
- Stored performance terms include `Qcool_J`, `W1_J`, `Wunload_recovered_J`, stage pump work, total work and COP. The identity `Wtotal_for_COP = W1 + Wunload_recovered + Wpump` holds with a maximum residual of `0 J` across the archive. The pump stage-sum identity has a maximum residual of `2.17 × 10⁻¹⁹ J`.
- The archive contains aggregate SMA-state and internal-fluid energy terms and several residual fields. The three system-residual fields are numerically identical in this export, so their independence has not been established.
- The largest internal-endpoint to named-port temperature gap is about `13 K`. A field endpoint therefore cannot define port ownership by itself.

- `v12-learning-existing63-20260910` 包含 63 个工况和 63 个第一循环，每个循环均有第 2 阶段和第 4 阶段换热记录。
- 每个换热阶段包含 50 点局部时间、实际质量流量和压力指令轨迹、HTF 进出口温度，以及 `50 × 101` 的内部 HTF 温度场。
- 已存储性能项包括 `Qcool_J`、`W1_J`、`Wunload_recovered_J`、分阶段泵功、总功和 COP。归档中恒等关系 `Wtotal_for_COP = W1 + Wunload_recovered + Wpump` 的最大残差为 `0 J`，泵功分阶段求和最大残差为 `2.17 × 10⁻¹⁹ J`。
- 归档包含 SMA 状态能量和内部流体能量的聚合项，以及多个残差字段。三个系统残差字段在该导出中数值完全相同，因此尚未证明它们来自独立来源。
- 内部端点与命名端口温度的最大差约为 `13 K`，因此不能仅凭场端点确定端口归属。

The machine-readable re-audit is stored in [audit.json](../evidence/local_studies/hro_energy_boundary_20261124/audit.json), with per-stage records in [stage_records.json](../evidence/local_studies/hro_energy_boundary_20261124/stage_records.json). It records the dataset file hashes and makes no solver calls.

机器可读复审结果保存在 [audit.json](../evidence/local_studies/hro_energy_boundary_20261124/audit.json)，分阶段记录见 [stage_records.json](../evidence/local_studies/hro_energy_boundary_20261124/stage_records.json)。记录包含数据集文件哈希，未调用物理求解器。

The source-to-export gap is recorded in [HRO energy export patch plan](HRO_ENERGY_EXPORT_PATCH_PLAN.md). The hook source contains environment, pipe-method, flow-direction and topology fields, while the current exporter omits them from the HDF5 whitelist. This narrows the next physical-data increment without changing the current HRO model input contract.

源代码到导出缺口记录在[能量导出契约补丁计划](HRO_ENERGY_EXPORT_PATCH_PLAN.md)。hook 源代码包含环境热、管路方法、流量方向和拓扑字段，但当前导出器没有将其加入 HDF5 白名单。这使下一次物理数据增量可以精确实施，同时保持当前 HRO 输入契约不变。

The source-level semantic audit was rerun against the hashed `v12-learning-existing63-20260910` export. It reproduced the same hook and exporter hashes and confirmed that all seven semantic fields remain present in the physical hook but absent from the archived HDF5 whitelist. The current evidence is [audit.json](../evidence/local_studies/hro_energy_source_semantics_20261126_r3/audit.json).

针对带哈希的 `v12-learning-existing63-20260910` 导出重新进行了源级语义审计。审计复现了相同的 hook 和 exporter 哈希，并确认 7 个语义字段仍存在于物理 hook，但全部不在归档 HDF5 白名单中。当前证据见 [audit.json](../evidence/local_studies/hro_energy_source_semantics_20261126_r3/audit.json)。

The blank manifest gate is recorded in [hro_energy_contract_manifest_20261124/audit.json](../evidence/local_studies/hro_energy_contract_manifest_20261124/audit.json). It reports 11 unresolved semantic fields and keeps autonomous energy acceptance closed.

空白 manifest 门状态记录在 [hro_energy_contract_manifest_20261124/audit.json](../evidence/local_studies/hro_energy_contract_manifest_20261124/audit.json)。当前仍有 11 个语义字段未解决，自主能量接受继续关闭。

The manifest loader now treats non-string semantic declarations and non-object port groups as schema issues. They remain blocking even when a value would be truthy after string conversion. The template-level audit in [hro_energy_contract_manifest_20261127_r1/audit.json](../evidence/local_studies/hro_energy_contract_manifest_20261127_r1/audit.json) verifies the structural gate with zero training and zero solver calls.

manifest 加载器现在会把非字符串语义声明和非对象端口分组标记为 schema issue。即使这些值转换成字符串后非空，它们仍然阻断能量门。模板级审计见 [hro_energy_contract_manifest_20261127_r1/audit.json](../evidence/local_studies/hro_energy_contract_manifest_20261127_r1/audit.json)，该审计在 0 次训练和 0 次求解器调用下核验了结构门禁。

The historical field-level contract matrix is preserved in [hro_energy_contract_matrix_20261126_r1/audit.json](../evidence/local_studies/hro_energy_contract_matrix_20261126_r1/audit.json). The current-source read-only matrix is [hro_energy_contract_matrix_20261203_r3/summary.json](../evidence/local_studies/hro_energy_contract_matrix_20261203_r3/summary.json), with replay checks in [verification.json](../evidence/local_studies/hro_energy_contract_matrix_20261203_r3/verification.json). It binds the relocated 63-case archive, the latest source-semantics audit and the WP4 exporter matrix; all 8 boundaries remain open, while the required trajectories and arithmetic work identities remain verifiable. The matrix is a verification record and does not open the energy gate.

历史字段级能量契约矩阵保留在 [hro_energy_contract_matrix_20261126_r1/audit.json](../evidence/local_studies/hro_energy_contract_matrix_20261126_r1/audit.json)。当前源级只读矩阵见 [hro_energy_contract_matrix_20261203_r3/summary.json](../evidence/local_studies/hro_energy_contract_matrix_20261203_r3/summary.json)，回放核验见 [verification.json](../evidence/local_studies/hro_energy_contract_matrix_20261203_r3/verification.json)。它绑定迁移后的 63 工况归档、最新源语义审计和 WP4 导出矩阵；8 项边界全部保持开放，同时必需轨迹和算术功恒等关系可复核。该矩阵属于核验记录，不会打开能量门。

## Contract boundary / 契约边界

| Contract item / 契约项 | Archived signal / 归档信号 | Boundary status / 边界状态 |
|---|---|---|
| Realized signed mass flow / 实际有符号质量流量 | `mass_flow_t_kgps` is finite for all 126 exchange stages | Values are present, while the sign convention is undocumented / 数值存在，符号约定未记录 |
| Pressure command / 压力指令 | `pressure_pi_command_MPa_t` is finite for all 126 exchange stages | The MPa unit is encoded in the field name, while command semantics and sign convention remain open / 字段名含 MPa 单位，指令语义和符号约定仍开放 |
| Port temperature / 端口温度 | `htf_T_in_t_K`, `htf_T_out_t_K` | Values are present, while physical owner and orientation metadata are absent / 数值存在，物理归属和方向元数据缺失 |
| Mechanical and pump work / 机械功与泵功 | Stored performance terms and arithmetic identities | Archive convention is recoverable, while motor or electrical boundaries are absent / 归档口径可恢复，电机和电功边界缺失 |
| Storage / 储能 | `Q_sma_state_J`, `Q_internal_pipe_fluid_J`, `Q_sma_htf_J` | Aggregate terms are present, while sensible, latent and restart ownership are not separated / 聚合项存在，显热、潜热和重启归属未拆分 |
| Environment heat / 环境热 | No `Q_environment_J` export | Missing / 缺失 |
| Internal-fluid method / 内部流体方法 | Internal temperature field is present | Method and temperature-estimation provenance are absent / 方法和温度估计来源缺失 |
| Independent closure / 独立闭合 | Residual fields are present and numerically aliased | Independent source and sign convention are unproven / 独立来源和符号约定未证明 |

The compact HRO snapshots contain no mass-flow, pressure, port, work or storage keys. The HRO checkpoint remains a temperature state–field research result. Field RMSE is not converted into an autonomous COP or performance claim.

紧凑 HRO 快照不包含质量流量、压力、端口、功或储能字段。HRO 检查点继续定位为温度状态—场研究结果。场 RMSE 不转换为自主 COP 或性能结论。

## Adapter and remaining evidence / 适配器与剩余证据

The channel-aware adapter in [`SciML/evaluation/archived_energy_readout.py`](../SciML/evaluation/archived_energy_readout.py) loads an observed exchange stage, validates its arrays and computes port-heat and hydraulic-work diagnostics. It marks those values as audit-only and raises `EnergyContractIncomplete` when an autonomous energy claim is requested. The current HRO input contract remains unchanged.

带通道语义的适配器位于 [`SciML/evaluation/archived_energy_readout.py`](../SciML/evaluation/archived_energy_readout.py)。它读取观测换热阶段，验证数组并计算端口热量和液压功诊断值。适配器将这些数值标记为仅供审计，并在请求自主能量结论时抛出 `EnergyContractIncomplete`。当前 HRO 输入契约保持不变。

A refreshed read-only audit now evaluates all **63 cases and 126 exchange stages** directly from the relocated archived `case_index.csv`, `cycle_index.csv` and `fields.h5`. The archive identities remain exact, with maximum residuals of `0 J` for the COP and total-work identities and `2.17 × 10⁻¹⁹ J` for the pump-stage sum. Fixed-property observed-port quadrature differs from stored `Q_sma_htf_J` by a mean absolute **0.00793 J** and a maximum **0.02122 J**. The internal-field endpoint to named-port gap remains about **13 K**. This report is an observed-readout diagnostic and explicitly records that historical raw source paths could not be reverified after relocation.

重新进行的只读审计直接读取迁移后的归档 `case_index.csv`、`cycle_index.csv` 和 `fields.h5`，覆盖 **63 个工况和 126 个换热阶段**。归档恒等关系仍精确成立，COP 和总功恒等关系最大残差为 `0 J`，泵功分阶段求和最大残差为 `2.17 × 10⁻¹⁹ J`。固定物性下的观测端口积分与存储 `Q_sma_htf_J` 的平均绝对差为 **0.00793 J**，最大绝对差为 **0.02122 J**。内部场端点与命名端口的差异仍约为 **13 K**。该报告属于观测读出诊断，并明确记录原始文件迁移后无法重新核验历史 source path。

The machine-readable report is [archived_energy_readout_v12_20261125_r1/summary.json](../evidence/local_studies/archived_energy_readout_v12_20261125_r1/summary.json). It does not change the energy gate or authorize a field-to-COP claim.

机器可读报告见 [archived_energy_readout_v12_20261125_r1/summary.json](../evidence/local_studies/archived_energy_readout_v12_20261125_r1/summary.json)。该报告不改变能量门，也不授权场到 COP 的结论。

A field-to-energy model still requires explicit flow and port sign conventions, storage ownership across restarts, environment heat, internal-fluid method metadata and a residual assembled from independently exported terms. The energy gate remains open until those invariants are verified.

场到能量模型仍需明确流量与端口符号约定、跨重启储能归属、环境热、内部流体方法元数据，以及由独立导出项组装的残差。在这些不变量得到验证前，能量门保持开放。
