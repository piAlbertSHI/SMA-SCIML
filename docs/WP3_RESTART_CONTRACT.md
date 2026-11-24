# WP3 restart contract / WP3 重启契约

The sealed historical state snapshot preserves 118 stage transitions and explicit restart rows. A separate manifest now defines the semantic fields required before a multi-cycle state model can claim a closed restart interface.

封存历史状态快照保留 118 条阶段转移和显式 restart 行。仓库新增独立 manifest，规定多循环状态模型在声明重启接口闭合前必须提供的语义字段。

## Required ownership declarations / 必需归属声明

- owner of the state passed from stage 4 into the next cycle
- owner of hidden path, side and fluid storage
- policy for inactive placeholder fields
- authority between recorded stage-start state and requested defaults
- transition ownership for stage 2→3, stage 4→5 and stage 4→next-cycle stage 1

- 第 4 阶段传入下一循环的状态归属
- 隐藏管路、侧路和流体储能归属
- 非活动占位字段的使用规则
- 记录阶段起点状态与请求默认值之间的优先级
- 第 2→3、第 4→5 和第 4→下一循环第 1 阶段的转移归属

The blank-manifest audit is [audit.json](../evidence/local_studies/wp3_restart_contract_20261124/audit.json). It reports the observed transition structure while keeping the autonomous restart claim closed.

空白 manifest 审计见 [audit.json](../evidence/local_studies/wp3_restart_contract_20261124/audit.json)。该审计记录现有转移结构，并保持自主重启结论关闭。

The template is [restart contract template](../docs/RESTART_CONTRACT_MANIFEST_TEMPLATE.json). The validator rejects incomplete ownership declarations and never infers hidden storage from array continuity.

模板见[重启契约模板](RESTART_CONTRACT_MANIFEST_TEMPLATE.json)。验证器拒绝不完整的归属声明，不会从数组连续性推断隐藏储能。
