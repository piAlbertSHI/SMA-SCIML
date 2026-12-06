# HRO time-gated HTF residual audit / HRO 时间门控 HTF 残差审计

This screen adds a zero-entry, time-gated residual head to the fluid decoder. The residual is multiplied by the square of normalized local time, so it cannot alter the decoded field at time zero. The explicit state transition, recurrent memory and SMA decoder path remain unchanged.

该筛选在流体解码器中加入时间门控残差头。残差乘以归一化局部时间的平方，因此不会改变 time-zero 解码场。显式状态转移、循环记忆和 SMA 解码路径保持不变。

## Fixed screen / 固定筛选

The comparison used the six fit cases and two material-stratified validation cases, one fixed seed, 80 updates, batch size 2, the protected-state loss, 51 jittered spatial queries and a residual scale of `0.25`. No sealed test case or physical solver call was used.

比较使用 6 个拟合工况和 2 个材料分层验证工况、一个固定种子、80 次更新、批大小 2、状态保护损失、51 个带抖动空间查询点以及 `0.25` 残差尺度。没有使用封存测试工况，也没有调用物理求解器。

## Internal validation result / 内部验证结果

| Metric / 指标 | Protected-state control / 状态保护对照 | Time-gated residual / 时间门控残差 | Change / 变化 |
|---|---:|---:|---:|
| Combined future field RMSE / 合并后续场 RMSE | 1.1263 K | **1.1177 K** | −0.76% |
| SMA late RMSE / SMA 后段 RMSE | 1.4000 K | **1.3942 K** | −0.42% |
| HTF late RMSE / HTF 后段 RMSE | 0.7585 K | **0.7443 K** | −1.88% |
| Parameter 1 combined field / Parameter 1 合并场 | 0.8793 K | **0.8730 K** | −0.73% |
| Parameter 2 combined field / Parameter 2 合并场 | 1.3269 K | **1.3166 K** | −0.78% |
| Maximum state regression / 最大状态退步 | 0.00% | 0.29% | within 5% gate |

The single-seed screen passed state, entry, material-field and late-SMA gates. The result was retained as a research candidate until the matched confirmation was completed. The completed three-seed confirmation and fixed third-cycle post-selection replay are recorded in [the confirmation report](HRO_TIME_GATED_RESIDUAL_CONFIRMATION_20261130.md).

单种子筛选通过状态、入口、材料场和 SMA 后段门禁。在完成同预算确认前，该结果仅作为研究候选。三种子确认、200 次更新精确回放和固定第三循环选择后审计已经完成，结果见[确认报告](HRO_TIME_GATED_RESIDUAL_CONFIRMATION_20261130.md)。

A preliminary single-seed replay on the four sealed historical cases gives Cycle 3 · Cooling stage HTF field RMSE **1.181 K** versus **1.195 K** for the matched control. Cycle 3 · Cooling stage SMA field RMSE is **1.583 K** versus **1.577 K** for the control. This is descriptive post-selection evidence from one seed and does not replace the pending confirmation.

对 4 个封存历史工况进行的单种子初步回放得到 Cycle 3 · Cooling stage HTF 场 RMSE **1.181 K**，对照为 **1.195 K**。Cycle 3 · Cooling stage SMA 场 RMSE 为 **1.583 K**，对照为 **1.577 K**。该结果属于单种子选择后描述性证据，不能替代待完成的确认。

The improvement is consistent with the diagnosed error pattern. A residual that is inactive at entry can target late fluid propagation while leaving the hard initial-value construction intact. The current evidence does not establish long-horizon or unseen-material behavior.

该改善与当前误差模式一致。入口处关闭的残差可以针对后段流体传播，同时保持硬初值结构。当前证据仍不能建立长时或未见材料行为。

## Evidence / 证据

- [Screen summary](../evidence/experiments/hro_time_residual_screen_20261126/summary.json)
- [Screen protocol](../evidence/experiments/hro_time_residual_screen_20261126/protocol.json)
- [Matched confirmation runner](../examples/confirm_hro_time_residual.py)
- [Matched three-seed confirmation](../evidence/experiments/hro_time_residual_confirmation_20261130_r1/summary.json)
- [Confirmation post-selection audit](../evidence/local_studies/hro_time_residual_confirmation_postselection_20261130_r1/summary.json)
- [Preliminary post-selection audit](../evidence/local_studies/hro_time_residual_postselection_20261126/summary.json)
- [Model implementation](../SciML/models/v13/hierarchical_operator.py)
- [Contract test](../SciML/tests/test_hierarchical_operator.py)
