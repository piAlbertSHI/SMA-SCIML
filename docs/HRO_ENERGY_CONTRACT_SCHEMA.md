# HRO energy contract schema / HRO 能量契约 schema

The current HRO predictor is a temperature state–field model. The schema distinguishes archived signals from the semantic guarantees required before a field-to-performance or field-to-COP claim can be made.

当前 HRO 预测器是温度状态—场模型。本 schema 区分归档中已有的信号，以及形成场到性能或场到 COP 结论前必须满足的语义保证。

## Required record / 必需记录

| Group / 分组 | Required field / 必需字段 | Unit / 单位 | Archive observation / 归档观测 | Contract status / 契约状态 |
|---|---|---|---|---|
| Flow / 流量 | Realized signed mass flow | kg/s | `mass_flow_t_kgps` exists for 126 exchange stages | Sign convention open / 符号约定开放 |
| Control / 控制 | Pressure-command trajectory | MPa in field name | `pressure_pi_command_MPa_t` exists for 126 exchange stages | Command semantics and sign convention open / 指令语义和符号约定开放 |
| Port / 端口 | Port temperature value and owner | K, owner enum | Inlet and outlet trajectories exist | Owner and orientation metadata open / 归属和方向元数据开放 |
| Work / 功 | Mechanical and pump work convention | J | Stored terms and arithmetic identities exist | Motor/electrical boundary open / 电机和电功边界开放 |
| Storage / 储能 | Sensible, latent and restart storage terms | J | Aggregate state and fluid terms exist | Decomposition and restart ownership open / 分解和重启归属开放 |
| Environment / 环境 | Environment heat term | J | No explicit export | Missing / 缺失 |
| Internal pipe / 内部管路 | Internal-fluid method and temperature estimate | declared method, K | Internal temperature field exists | Method provenance open / 方法来源开放 |
| Closure / 闭合 | Independent signed energy residual | J | Residual fields exist | Independent source unproven / 独立来源未证明 |

The full archive check is in [hro_energy_boundary_20261124/audit.json](../evidence/local_studies/hro_energy_boundary_20261124/audit.json). The compact model snapshots remain listed separately because they do not include the archived readout channels.

完整归档检查见 [hro_energy_boundary_20261124/audit.json](../evidence/local_studies/hro_energy_boundary_20261124/audit.json)。紧凑模型快照单独列出，因为其中不包含归档读出通道。

## Required invariants / 必需不变量

1. Every field sample carries case, cycle, stage, time and spatial coordinates.
2. Every port temperature identifies its physical owner and orientation.
3. The flow sign convention is recorded with the pressure and work convention.
4. Stage restart stores the state and energy ownership needed by the next stage.
5. The closure residual is computed from independently exported terms. It is not reconstructed from the same derived label used as a target.
6. A field-only checkpoint cannot pass the energy gate while any required semantic channel is unresolved.

1. 每个场样本必须带有工况、循环、阶段、时间和空间坐标。
2. 每个端口温度必须标明物理归属和方向。
3. 流量符号约定必须与压力和功的约定一起记录。
4. 阶段重启必须保存下一阶段所需的状态和能量归属。
5. 闭合残差必须由独立导出的项计算，不能由与标签相同的派生量反推。
6. 只要必需语义通道仍未解决，温度场检查点就不能通过能量门。

## Current decision / 当前决定

The archived data provide useful audit channels and recoverable arithmetic identities. They do not yet satisfy the independent contract. The HRO checkpoint remains a temperature state–field research result. Any future energy or COP model must bind to an input manifest that preserves the archived channels and adds the missing semantic metadata and independent closure terms.

归档数据提供了有价值的审计通道和可恢复的算术恒等关系，但尚未满足独立契约。HRO 检查点继续定位为温度状态—场研究结果。后续能量或 COP 模型必须绑定保留归档通道的输入 manifest，并补充缺失的语义元数据和独立闭合项。
