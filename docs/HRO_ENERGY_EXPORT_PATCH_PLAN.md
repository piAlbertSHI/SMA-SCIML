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

## Current exporter increment audit / 当前导出增量审计

The reproducible read-only audit is [audit.json](../evidence/local_studies/wp4_export_increment_20261202_r1/audit.json),
with the field-level matrix in [field_matrix.csv](../evidence/local_studies/wp4_export_increment_20261202_r1/field_matrix.csv).
It binds the current source pair and the archived dataset to these hashes:

| Bound artifact | SHA-256 prefix | Result |
|---|---|---|
| `Run_Simulink_Exchange_Hook.m` | `24fe55e48987aec4…` | all 9 required semantic fields are present in the hook |
| `Export_SCIML_V11_Case.m` | `e585ca4b5cc3dad7…` | none of the 9 required semantic fields is whitelisted |
| archived `fields.h5` | `4d9979f58e44cff4…` | none of the 9 required semantic fields is stored |

The required set is `Q_environment_J`, the internal-fluid method and sign convention, the signed mass-flow
direction, the two heat-rejection stage SMA port probes, the two cooling stage SMA port probes, and `pipe_energy_carryover_model`.
The hook also exposes seven adjacent diagnostics (stage-specific environment and internal-fluid terms, carryover
energy and temperature), which are recorded in the matrix as recommended additions.

必需字段包括 `Q_environment_J`、内部流体方法和符号约定、有符号质量流量方向、两个放热阶段 SMA 端口探针、
两个冷却阶段 SMA 端口探针以及 `pipe_energy_carryover_model`。hook 还提供 7 个相邻诊断字段（分阶段环境热、
内部流体项、管路承接能量和承接温度），矩阵中将其列为推荐的同步补充项。

The source locations are concrete: the exporter builds the exchange record in `exchange_artifact` around lines
239–286 and the aggregate energy whitelist in `energy_artifact` around lines 290–298. The hook assembles the
semantic closure and port ownership around lines 7039–7064. Once a raw case bundle is recovered or a new physical
export is authorized, the exporter increment should add the fields through `select_fields`, then verify one real
case before any manifest is filled.

源代码位置已经确定：导出器在约第 239–286 行的 `exchange_artifact` 构建换热记录，在约第 290–298 行的
`energy_artifact` 定义聚合能量白名单；hook 在约第 7039–7064 行组装语义闭合项和端口归属。恢复一个原始工况包或获准进行新的物理导出后，才实施导出器增量；该增量通过 `select_fields` 加入字段，并在填写 manifest 前核验一个真实工况。

The audit status is intentionally **open**: it reports 9 source-to-export omissions, makes no solver call, and does
not change the HRO input contract. Exporting the fields is necessary but cannot by itself establish an independently
sourced signed residual or authorize an autonomous field-to-COP claim.

当前审计状态明确保持 **open**：已确认 9 项源代码到导出器的遗漏，没有调用求解器，也没有改变 HRO 输入契约。
导出这些字段是必要条件，但不能单独建立独立来源的有符号残差，也不能授权自主场到 COP 的结论。

## Historical raw-output availability / 历史原始输出可用性

The follow-up [raw replay audit](../evidence/local_studies/wp4_raw_replay_availability_20261202_r1/audit.json)
checked every source path recorded by the 63-case archive. All **63/63** case-request files remain present and
match their recorded SHA-256 values. The corresponding compact `sciml_case_v11.mat` artifacts, `run_result.mat`
files, and heat-rejection stage/cooling stage exchange checkpoints are present in **0/63** cases. The eight declared provenance input
roots remain available, but they contain no matching replay bundle for this corpus.

后续[原始输出审计](../evidence/local_studies/wp4_raw_replay_availability_20261202_r1/audit.json)逐项核对了 63 工况归档记录的源路径。**63/63** 个工况请求文件仍存在且 SHA-256 与记录一致；对应的紧凑 `sciml_case_v11.mat`、`run_result.mat` 及放热阶段/4 换热检查点在 **0/63** 个工况中存在。八个 provenance 输入根均仍可访问，但其中没有该数据集可用于回放的完整文件包。

Accordingly, the archived HDF5 cannot reconstruct the omitted semantics from its existing values. A real-case export
check requires either recovery of the original output bundle or a separately authorized physical case run. The
current learning-work constraints do not permit launching a new MATLAB case for this purpose. An exporter-only code
change or a synthetic structure check would not substitute for real-case validation and would not close the energy
gate.

因此，现有 HDF5 不能从当前归档值反向重建缺失语义。真实工况导出核验需要恢复原始输出包，或另行批准新的物理工况。当前学习任务约束不允许为此启动新的 MATLAB 工况。只修改导出器或用合成结构检查，均不能替代真实工况验证，也不能关闭能量门。
