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

The blank-manifest audit is [audit.json](../evidence/local_studies/wp3_restart_contract_20261124_r2/audit.json). It reports the observed transition structure while keeping the autonomous restart claim closed.

空白 manifest 审计见 [audit.json](../evidence/local_studies/wp3_restart_contract_20261124_r2/audit.json)。该审计记录现有转移结构，并保持自主重启结论关闭。

The explicit transition audit [audit.json](../evidence/local_studies/wp3_transition_semantics_20261124/audit.json) verifies 26 stage-2→3 pairs, 14 stage-4→5 pairs and 14 stage-4→next-cycle-stage-1 pairs with zero absolute difference. It also verifies that inactive state blocks remain unchanged under the declared stage masks. This closes array alignment and explicit-state ownership for the observed archive, while physical storage semantics and the separate learned hidden vector remain open.

显式转移审计 [audit.json](../evidence/local_studies/wp3_transition_semantics_20261124/audit.json) 验证了 26 对第 2→3 阶段、14 对第 4→5 阶段和 14 对第 4→下一循环第 1 阶段的转移，绝对差异均为零。审计还验证非活动状态块在声明的阶段掩码下保持不变。该结果闭合了现有归档中的数组对齐和显式状态归属，但物理储能语义以及独立的学习型隐状态仍然开放。

The audit separates two different memory concepts. The 515-dimensional explicit state contains the 101-point physical `memory_K` block. HRO also carries a separate 256-dimensional learned GRU vector. The operator initializes that vector to zeros when no memory is supplied and carries the GRU output between stage calls. The sealed historical snapshot contains no serialized GRU vector, so explicit-state continuity does not verify hidden-storage ownership or a restart policy.

审计区分两类不同的记忆。515 维显式状态包含 101 点物理 `memory_K` 块。HRO 还携带独立的 256 维学习型 GRU 向量。未提供 memory 时，算子将该向量初始化为零，并在阶段调用之间传递 GRU 输出。封存历史快照没有序列化 GRU 向量，因此显式状态连续性不能验证隐状态归属或重启策略。

The template is [restart contract template](../docs/RESTART_CONTRACT_MANIFEST_TEMPLATE.json). The validator rejects incomplete ownership declarations and never infers hidden storage from array continuity.

模板见[重启契约模板](RESTART_CONTRACT_MANIFEST_TEMPLATE.json)。验证器拒绝不完整的归属声明，不会从数组连续性推断隐藏储能。
