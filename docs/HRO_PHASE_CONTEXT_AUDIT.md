# HRO phase-context decoder audit / HRO 相分数条件解码器审计

This screen tests a decoder-only phase-context branch for the remaining third-cycle HTF error. It summarizes the current SMA phase field with its mean, spread, two endpoints, minimum and maximum, then injects the six values into a zero-initialized residual projection before coordinate decoding. The explicit state transition and recurrent memory do not receive this branch.

该筛选针对第三循环 HTF 误差测试只作用于解码器的相分数条件分支。模型从当前 SMA 相分数场提取均值、离散度、两端点、最小值和最大值，共 6 个摘要量，再通过零初始化残差投影加入坐标解码。显式状态转移和循环记忆不接收该分支。

## Fixed protocol / 固定协议

The comparison reused the six fit cases and two material-stratified validation cases. It used one fixed seed, 80 updates, batch size 2, AdamW with learning rate `3e-4`, 51 jittered spatial queries, field weights `[1.0, 1.5]`, entry-time weight `0.5`, time-zero entry-field weight `0.75` and the protected state-block weights. The two residual scales were `0.25` and `0.50`. No sealed test case or physical solver call was used.

比较沿用 6 个拟合工况和 2 个材料分层验证工况。实验使用一个固定种子、80 次更新、批大小 2、学习率 `3e-4` 的 AdamW、51 个带抖动空间查询点、场权重 `[1.0, 1.5]`、入口时间权重 `0.5`、time-zero 入口场权重 `0.75` 和状态保护权重。残差尺度为 `0.25` 与 `0.50`。封存测试工况和物理求解器均未使用。

## Results / 结果

| Candidate / 候选 | Combined future field / 合并后续场 K | SMA late / SMA 后段 K | Parameter 1 combined / Parameter 1 合并 K | Parameter 2 combined / Parameter 2 合并 K | Max state regression / 最大状态退步 |
|---|---:|---:|---:|---:|---:|
| Protected-state control / 状态保护对照 | 1.1263 | 1.4000 | 0.8793 | 1.3269 | 0.00% |
| Phase residual 0.25 / 相分数残差 0.25 | 1.1601 | 1.4740 | 0.9043 | 1.3679 | 0.03% |
| Phase residual 0.50 / 相分数残差 0.50 | 1.1612 | 1.4759 | 0.9050 | 1.3692 | 0.06% |

Both phase-context candidates preserve the state gate, while both worsen entry error, material-stratified future-field error and late SMA error. The fixed gate rejects both candidates. The branch is retained as a negative architecture result and is not promoted to the HRO default.

两个相分数条件候选均保持状态门，但入口误差、材料分层后续场误差和 SMA 后段误差均退步。固定门禁拒绝两个候选。该分支作为架构负面结果保留，不提升为 HRO 默认方案。

The result narrows the explanation of the HTF plateau. A compact phase summary at the decoder input does not provide enough information to correct the material- and stage-dependent HTF propagation without disturbing the established entry and late-SMA behavior. The next high-value evidence remains an explicit physical export contract and a longer independent cycle cohort.

该结果缩小了 HTF 平台误差的解释范围。将紧凑相分数摘要加入解码器输入不足以在不破坏既有入口和 SMA 后段行为的情况下修正材料和阶段相关的 HTF 传播。下一步高价值证据仍是明确的物理导出契约和更长的独立循环工况。

## Evidence / 证据

- [Screen summary](../evidence/experiments/hro_phase_context_screen_20261126/summary.json)
- [Screen protocol](../evidence/experiments/hro_phase_context_screen_20261126/protocol.json)
- [Model implementation](../SciML/models/v13/hierarchical_operator.py)
- [Contract test](../SciML/tests/test_hierarchical_operator.py)
