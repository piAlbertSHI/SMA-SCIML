# Parameter 2 transition-residual screen / Parameter 2 转移残差筛选

The HTF stage audit and two objective-weight screens suggested a causal cooling stage residual. A new HRO head was implemented with zero initialization, a material feature gate and an HTF4-only state correction at cooling stage. The control path does not instantiate the head. The candidate path requires explicit two-component material features and preserves exact checkpoint serialization.

HTF 分阶段审计和两轮目标函数权重筛选指向了 cooling stage 因果残差。该项 HRO 实现包含一个零初始化、带材料特征门控、只在 cooling stage 修正 HTF4 状态的残差头。对照路径不实例化该头。候选路径要求显式的双分量材料特征，并保持检查点精确序列化。

The fixed-budget screen used the selected fluid decoder, the same six fit cases and two validation cases, one seed and 80 updates. It made no physical solver calls.

固定预算筛选使用选定的流体解码器、相同的 6 个拟合工况和 2 个验证工况、1 个种子和 80 次更新。没有调用物理求解器。

| Candidate / 候选 | HTF late RMSE / HTF 后段 RMSE | Max state regression / 最大状态退步 | HTF entry gate / HTF 入口门 | Late SMA change / 后段 SMA 变化 | Decision / 决策 |
|---|---:|---:|---|---:|---|
| Control | 0.740 K | 0.0% | Pass | 0.0% | Reference |
| Parameter 2 residual, scale 0.10 | 0.645 K | 10.22% | Fail | +31.83% | Reject |
| Parameter 2 residual, scale 0.25 | 0.645 K | 10.22% | Fail | +31.80% | Reject |

The residual head lowers the HTF late profile but violates the protected-state contract before it can be considered for multi-seed confirmation. The two scales produce nearly identical damage, which indicates that the shared transition representation moves outside the safe local correction regime. The architecture remains available as a research branch and is not part of the promoted HRO default.

残差头降低了 HTF 后段剖面误差，但在进入多种子确认前就违反了状态保护契约。两个幅度造成的退步几乎相同，说明共享转移表示已经离开安全的局部修正范围。该架构作为研究分支保留，不纳入晋级的 HRO 默认路径。

The first run stopped during validation because the material-conditioned inference path did not pass case IDs into the scorer. That implementation failure is preserved in the sibling directory with no summary promotion. The corrected r2 screen completed and was replay-verified.

第一次运行在验证阶段停止，原因是材料条件推理路径没有将工况 ID 传入评分器。该实现失败保留在相邻目录中，没有晋级摘要。修正后的 r2 筛选完成并通过回放核验。

## Evidence / 证据

- [Corrected screen summary](../evidence/experiments/hro_recas_transition_residual_screen_20261126_r2/summary.json)
- [Corrected replay protocol](../evidence/experiments/hro_recas_transition_residual_screen_20261126_r2/protocol.json)
- [Pre-fix failed run](../evidence/experiments/hro_recas_transition_residual_screen_20261126/protocol.json)
- [Implementation](../SciML/models/v13/hierarchical_operator.py)
- [Current readiness record](../evidence/local_studies/project_readiness_20261125_r50/readiness.json)

Fresh training calls in the corrected screen: **3**. Fresh physical solver calls: **0**.

修正筛选中的新增训练调用：**3**。新增物理求解调用：**0**。
