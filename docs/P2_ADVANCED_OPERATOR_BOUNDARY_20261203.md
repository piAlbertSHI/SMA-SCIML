# P2 advanced operator boundary audit / P2 高级算子边界审计 — 2026-12-03

## English

### Scope

This read-only audit consolidates the saved advanced operator evidence and checks the current implementation contracts. It covers the regular-grid `SpaceTimeFNO2d`, the path-graph `PathGraphSpaceTimeOperator`, the matched Fourier-feature operator and DeepONet references, and the deterministic POD/Ridge reference. It reuses existing reports and checkpoints; no model was fitted, no calibration or test field was read, and no physical solver was called.

### Capability matrix

| Branch | Role | Saved field result | Grid contract | Current boundary |
|---|---|---:|---|---|
| POD/Ridge rank-16 | Same-split deterministic reference | 1.091 K | Recorded uniform grid | Reference only |
| SpaceTimeFNO2d | Regular-grid spectral branch | 3.892 K on the earlier observed-entry split; **1.933 K** in the normalized same-fold parity screen | Uniform time and space required | Interpolated resolution changes were −0.22% and +0.20%; no independent mesh truth |
| PathGraphSpaceTimeOperator | Path-graph spatial branch | 2.958 K on the saved observed-entry split | Strictly increasing grids; nonuniform spatial query accepted | Nonuniform diagnostic changed RMSE by −1.11% using interpolated truth; no independent grid truth |
| Fourier-feature operator / DeepONet | Matched WP4 coordinate/operator references | Saved six-fold WP4 OOF contract | Common 50 × 101 field contract | No independent grid or topology transfer evidence |

The normalized FNO2D parity result is the fairer FNO2D comparison because its conditioning normalization and loss preprocessing match the other operator branches. It remains a research branch: its 1.933 K score is above the matched Fourier-feature and dense MLP references, and it does not establish transfer beyond the frozen cohort.

### Interface smoke check

The current source implementations were instantiated in CPU float64 with two samples, seven local-time points and eleven radial points. Both branches returned finite tensors with shape `(2, 2, 7, 11)` and exactly reproduced the supplied entry field at local time zero. FNO2D correctly rejected a nonuniform spatial grid; the path-graph operator accepted the same strictly increasing nonuniform grid and preserved the entry field.

This confirms an implementation contract, not a scientific generalization result. The graph branch's nonuniform support is an architectural capability. The saved nonuniform result still interpolates both truth and entry data from the original uniform grid.

### Decision and next step

The graph and FNO2D branches are complementary research components. Keep the graph branch for nonuniform-query and topology-oriented development, and keep FNO2D for regular-grid spectral comparisons. Do not promote either branch or start another large same-split training screen from this audit. The next substantive comparison requires an independent frozen cohort or an explicitly authorized new-data budget; the current independent-validation gate remains input-blocked.

### Evidence and reproduction

- [Audit script](../examples/audit_advanced_operator_boundary.py)
- [Protocol](../evidence/local_studies/advanced_operator_boundary_20261203_r1/protocol.json), [summary](../evidence/local_studies/advanced_operator_boundary_20261203_r1/summary.json), and [verification](../evidence/local_studies/advanced_operator_boundary_20261203_r1/verification.json)
- [Graph operator branch](GRAPH_OPERATOR_RESEARCH_BRANCH.md)
- [FNO2D branch](FNO2D_RESEARCH_BRANCH.md)
- [Normalized operator parity](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/summary.json)

New training calls: **0**. New physical-solver calls: **0**. Calibration/test fields read: **0**. Automatic model promotion: **no**.

## 中文

### 范围

本次只读审计汇总已保存的高级算子证据，并检查当前实现契约。范围包括规则网格 `SpaceTimeFNO2d`、路径图 `PathGraphSpaceTimeOperator`、匹配的 Fourier 特征算子与 DeepONet 参考，以及确定性的 POD/Ridge 参考。审计复用已有报告和检查点，没有重新拟合模型，没有读取校准或测试场，也没有调用物理求解器。

### 能力矩阵

| 分支 | 角色 | 已保存的场结果 | 网格契约 | 当前边界 |
|---|---|---:|---|---|
| POD/Ridge rank-16 | 同划分确定性参考 | 1.091 K | 已记录规则网格 | 仅作参考 |
| SpaceTimeFNO2d | 规则网格频谱分支 | 早期入口观测划分为 3.892 K；归一化同折对照为 **1.933 K** | 时间和空间都要求均匀网格 | 插值分辨率变化为 −0.22% 和 +0.20%；没有独立网格真值 |
| PathGraphSpaceTimeOperator | 路径图空间分支 | 已保存入口观测划分为 2.958 K | 支持严格递增网格，可查询非均匀空间网格 | 使用插值真值的非均匀诊断变化为 −1.11%；没有独立网格真值 |
| Fourier 特征算子 / DeepONet | 匹配的 WP4 坐标/算子参考 | 已保存六折 WP4 OOF 契约 | 共用 50 × 101 场契约 | 没有独立网格或拓扑迁移证据 |

归一化 FNO2D 同折结果是更公平的 FNO2D 对照，因为它的条件归一化和损失预处理与其他算子分支一致。它仍然只是研究分支：1.933 K 仍高于匹配的 Fourier 特征算子和稠密 MLP 参考，也不能证明冻结工况之外的迁移能力。

### 接口烟雾核验

本次在 CPU float64 下实例化当前源代码，使用两个样本、7 个局部时间点和 11 个径向点。两个分支都返回有限值张量，输出形状为 `(2, 2, 7, 11)`，并在局部时间零点严格复现给定入口场。FNO2D 正确拒绝非均匀空间网格；路径图算子接受同一个严格递增的非均匀网格，并保持入口场不变。

这确认的是实现契约，不是科学泛化结果。图分支支持非均匀查询属于架构能力；已保存的非均匀结果仍然把真值和入口数据都从原规则网格插值得到。

### 决策与下一步

图分支和 FNO2D 分支具有互补定位。保留图分支用于非均匀查询和拓扑方向开发，保留 FNO2D 用于规则网格频谱对照。本审计不晋级任何分支，也不从同一划分重新启动大型训练筛选。下一次实质性对照需要独立冻结队列或明确批准的新数据预算；当前独立验证门仍然因输入不足而暂停。

### 证据与复核

- [审计脚本](../examples/audit_advanced_operator_boundary.py)
- [协议](../evidence/local_studies/advanced_operator_boundary_20261203_r1/protocol.json)、[摘要](../evidence/local_studies/advanced_operator_boundary_20261203_r1/summary.json)和[核验记录](../evidence/local_studies/advanced_operator_boundary_20261203_r1/verification.json)
- [图算子分支](GRAPH_OPERATOR_RESEARCH_BRANCH.md)
- [FNO2D 分支](FNO2D_RESEARCH_BRANCH.md)
- [归一化算子对照](../evidence/local_studies/operator_case_grouped_fno2d_normalized_20261201_r1/summary.json)

新增训练调用：**0**。新增物理求解器调用：**0**。读取校准/测试场：**0**。自动模型晋级：**否**。
