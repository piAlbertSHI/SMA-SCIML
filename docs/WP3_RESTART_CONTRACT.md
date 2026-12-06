# WP3 restart contract / WP3 重启契约

The sealed historical state snapshot preserves 118 stage transitions and explicit restart rows. A separate manifest now defines the semantic fields required before a multi-cycle state model can claim a closed restart interface.

封存历史状态快照保留 118 条阶段转移和显式 restart 行。仓库新增独立 manifest，规定多循环状态模型在声明重启接口闭合前必须提供的语义字段。

## Required ownership declarations / 必需归属声明

- owner of the state passed from cooling stage into the next cycle
- owner of hidden path, side and fluid storage
- policy for inactive placeholder fields
- authority between recorded stage-start state and requested defaults
- transition ownership for heat-rejection stage→3, cooling stage→5 and cooling stage→next-cycle stage 1

- 冷却阶段传入下一循环的状态归属
- 隐藏管路、侧路和流体储能归属
- 非活动占位字段的使用规则
- 记录阶段起点状态与请求默认值之间的优先级
- 放热阶段→第 3 阶段、冷却阶段→第 5 阶段以及冷却阶段→下一循环第 1 阶段的转移归属

The blank-manifest audit is [audit.json](../evidence/local_studies/wp3_restart_contract_20261124_r2/audit.json). It reports the observed transition structure while keeping the autonomous restart claim closed.

空白 manifest 审计见 [audit.json](../evidence/local_studies/wp3_restart_contract_20261124_r2/audit.json)。该审计记录现有转移结构，并保持自主重启结论关闭。

The explicit transition audit [audit.json](../evidence/local_studies/wp3_transition_semantics_20261124/audit.json) verifies 26 heat-rejection stage→3 pairs, 14 cooling stage→5 pairs and 14 cooling stage→next-cycle-stage-1 pairs with zero absolute difference. It also verifies that inactive state blocks remain unchanged under the declared stage masks. This closes array alignment and explicit-state ownership for the observed archive, while physical storage semantics and the separate learned hidden vector remain open.

显式转移审计 [audit.json](../evidence/local_studies/wp3_transition_semantics_20261124/audit.json) 验证了 26 对第 2→3 阶段、14 对第 4→5 阶段和 14 对第 4→下一循环第 1 阶段的转移，绝对差异均为零。审计还验证非活动状态块在声明的阶段掩码下保持不变。该结果闭合了现有归档中的数组对齐和显式状态归属，但物理储能语义以及独立的学习型隐状态仍然开放。

The audit separates two different memory concepts. The 515-dimensional explicit state contains the 101-point physical `memory_K` block. HRO also carries a separate 256-dimensional learned GRU vector. The operator initializes that vector to zeros when no memory is supplied and carries the GRU output between stage calls. The sealed historical snapshot contains no serialized GRU vector, so explicit-state continuity does not verify hidden-storage ownership or a restart policy.

审计区分两类不同的记忆。515 维显式状态包含 101 点物理 `memory_K` 块。HRO 还携带独立的 256 维学习型 GRU 向量。未提供 memory 时，算子将该向量初始化为零，并在阶段调用之间传递 GRU 输出。封存历史快照没有序列化 GRU 向量，因此显式状态连续性不能验证隐状态归属或重启策略。

The template is [restart contract template](../docs/RESTART_CONTRACT_MANIFEST_TEMPLATE.json). The validator rejects incomplete ownership declarations and never infers hidden storage from array continuity.

模板见[重启契约模板](RESTART_CONTRACT_MANIFEST_TEMPLATE.json)。验证器拒绝不完整的归属声明，不会从数组连续性推断隐藏储能。

## Full-cohort runtime restart matrix / 全体工况运行时重启矩阵

The read-only matrix audit [summary.json](../evidence/local_studies/wp3_restart_matrix_20261202_r1/summary.json)
extends the single-case runtime check to all 12 sealed HRO cases, all available cycle boundaries, and three
existing composite checkpoints. It serialized **42** cycle-boundary payloads in total. Every payload contains the
515-dimensional explicit state, the 256-dimensional learned hidden vector, the cycle marker and the next-stage
marker. The resumed state and hidden trajectories matched uninterrupted execution with a maximum absolute
difference of **0.0** for every checkpoint and case. No training or physical-solver call was made, and no sealed
labels were used to select a model.

全体矩阵审计 [summary.json](../evidence/local_studies/wp3_restart_matrix_20261202_r1/summary.json) 将单工况运行时检查扩展到封存的 12 个 HRO 工况、所有可用循环边界和 3 个已有复合检查点，共序列化 **42** 个循环边界重启载荷。每个载荷均包含 515 维显式状态、256 维学习型隐状态、循环标记和下一阶段标记。所有检查点和工况的重启状态与隐状态轨迹均与不切分运行逐点一致，最大绝对差异为 **0.0**。该审计没有训练、没有物理求解器调用，也没有使用封存标签进行模型选择。

Replacing the persisted hidden vector with zeros changed all 42 continuations. The largest observed zero-hidden
diagnostic differences were 0.250164 in the explicit state and 0.576933 in the hidden vector. This confirms that
the learned hidden vector is required by the runtime continuation path; it does not assign that vector a physical
storage meaning. The case mix is balanced between **Parameter 1** and **Parameter 2** (six cases each).

将持久化隐状态清零后，42 个续接结果全部发生变化。清零隐状态诊断中的最大显式状态差异为 0.250164，
最大隐状态差异为 0.576933。这证明学习型隐状态是运行时连续路径所必需的，但不能据此赋予它物理储能
含义。该矩阵中的工况在 **Parameter 1** 和 **Parameter 2** 之间各有 6 个。

The matrix closes the learned-model runtime serialization coverage for the tested checkpoints. Physical restart
ownership, inactive-field semantics and the port-level energy contract remain separate open gates.

该矩阵闭合了所测试检查点的学习型运行时序列化覆盖范围。物理重启归属、非活动字段语义和端口级能量契约
仍是独立的开放门禁。
