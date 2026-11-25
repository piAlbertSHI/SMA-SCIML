# Energy export contract patch plan / 能量导出契约补丁计划

The source-level audit found that the exchange hook already computes semantic terms that the current HDF5 exporter does not retain. The gap is visible in the frozen source pair and requires no new solver run to diagnose.

源代码级审计发现，换热 hook 已经计算了部分语义项，但当前 HDF5 导出器没有保留它们。该缺口可以通过冻结源代码对直接确认，不需要新的求解器运行。

## Source-to-export gap / 源代码到导出缺口

The hook contains fields for environment heat, internal-fluid method and sign convention, mass-flow direction, stage-specific port ownership, and pipe-energy carryover. The exporter currently whitelists the aggregate energy scalars and residuals but omits these semantic fields.

hook 中包含环境热、内部流体方法和符号约定、质量流量方向、分阶段端口归属及管路能量承接字段。当前导出器只白名单导出聚合能量标量和残差，遗漏了这些语义字段。

The current audit record is [audit.json](../evidence/local_studies/hro_energy_source_semantics_20261126_r3/audit.json). It binds the claim to hashes of `Run_Simulink_Exchange_Hook.m`, `Export_SCIML_V11_Case.m` and the archived `fields.h5`.

当前审计记录见 [audit.json](../evidence/local_studies/hro_energy_source_semantics_20261126_r3/audit.json)。记录绑定了 `Run_Simulink_Exchange_Hook.m`、`Export_SCIML_V11_Case.m` 和归档 `fields.h5` 的哈希。

## Required exporter increment / 导出器补充项

The next compatible exporter revision should carry the following fields per exchange stage.

下一版兼容导出器应为每个换热阶段补充以下字段。

- `Q_environment_J`
- `Q_internal_pipe_fluid_method`
- `Q_internal_pipe_fluid_sign_convention`
- `sma_htf_mass_flow_direction`
- stage-specific inlet and outlet owner/orientation fields
- `pipe_energy_carryover_model`
- the source-level port probe names and block paths

This increment should be accompanied by an independent residual assembled from the exported terms. Existing 63-case labels remain valid arithmetic records, while the energy gate stays open until a new manifest binds the semantic fields and residual provenance.

该补充应同时提供由导出项独立组装的残差。现有 63 例标签继续作为算术记录保留，能量门保持开放，直到新 manifest 绑定语义字段和残差来源。

The repository provides [`EnergyContractManifest`](../SciML/evaluation/energy_contract_manifest.py) and a blank [manifest template](ENERGY_CONTRACT_MANIFEST_TEMPLATE.json). Empty strings keep the gate closed. A manifest becomes complete only after all semantic declarations and four stage-port ownership entries are filled.

仓库提供 [`EnergyContractManifest`](../SciML/evaluation/energy_contract_manifest.py) 以及空白[manifest 模板](ENERGY_CONTRACT_MANIFEST_TEMPLATE.json)。空字符串会保持能量门关闭。只有所有语义声明和 4 个阶段端口归属均填写后，manifest 才会 complete。
