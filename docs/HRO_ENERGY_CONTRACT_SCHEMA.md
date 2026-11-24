# HRO energy contract schema / HRO 能量契约 schema

The current HRO predictor is a temperature state–field model. This schema defines the additional channels and invariants required before a field-to-performance or field-to-COP claim can be made.

当前 HRO 预测器是温度状态—场模型。本 schema 定义了在形成场到性能或场到 COP 结论前必须补充的通道和不变量。

## Required record / 必需记录

| Group / 分组 | Required field / 必需字段 | Unit / 单位 | Current status / 当前状态 |
|---|---|---|---|
| Flow / 流量 | Realized signed mass flow | kg/s | Missing |
| Control / 控制 | Pressure-command trajectory | Pa or declared pressure unit | Missing |
| Port / 端口 | Port temperature value and owner | K, owner enum | Missing |
| Work / 功 | Mechanical and pump work convention | J | Missing |
| Storage / 储能 | Sensible, latent and restart storage terms | J | Missing |
| Environment / 环境 | Environment heat term | J | Missing |
| Internal pipe / 内部管路 | Internal pipe-fluid method and temperature estimate | declared method, K | Missing |
| Closure / 闭合 | Independent signed energy residual | J | Missing |

## Required invariants / 必需不变量

1. Every field sample carries case, cycle, stage, time and spatial coordinates.
2. Every port temperature identifies its physical owner and orientation.
3. The flow sign convention is recorded with the pressure and work convention.
4. Stage restart stores the state and energy ownership needed by the next stage.
5. The closure residual is computed from independently exported terms. It is not reconstructed from the same derived label used as a target.
6. A field-only checkpoint cannot pass the energy gate while any required channel is absent.

1. 每个场样本必须带有工况、循环、阶段、时间和空间坐标。
2. 每个端口温度必须标明物理归属和方向。
3. 流量符号约定必须与压力和功的约定一起记录。
4. 阶段重启必须保存下一阶段所需的状态和能量归属。
5. 闭合残差必须由独立导出的项计算，不能由与标签相同的派生量反推。
6. 只要必需通道缺失，温度场检查点就不能通过能量门。

## Current decision / 当前决定

The existing archived labels satisfy export arithmetic identities for stored quantities. They do not satisfy this independent contract. The HRO checkpoint remains a temperature state–field research result. Any future energy or COP model must bind to a new data manifest containing the fields above.

现有归档标签满足存储量的导出算术恒等关系，但尚未满足该独立契约。HRO 检查点继续定位为温度状态—场研究结果。后续能量或 COP 模型必须绑定包含上述字段的新数据 manifest。

The machine-readable version is [contract_schema.json](../evidence/local_studies/hro_energy_boundary_20261123/contract_schema.json).
