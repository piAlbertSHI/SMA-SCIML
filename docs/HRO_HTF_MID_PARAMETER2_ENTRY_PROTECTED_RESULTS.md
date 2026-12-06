# Parameter 2-entry-protected mid-time HTF screen / Parameter 2 入口保护中段 HTF 筛选

This continuation kept the mid-time HTF projection strength at **0.05** and
retained the early-outer HTF protection. A second protected objective covered
the full-radial Parameter 2 HTF entry field at normalized time zero. The control and
candidate used the same archived checkpoints, optimizer states, random states,
sampling sequence, three seeds and 120-update budget. The screen used existing
fit and validation data and made zero physical-solver calls.

## Internal validation / 内部验证

Positive changes are regressions. Values are three-seed means relative to the
matched continuation control.

| Metric | Change |
|---|---:|
| Combined future field | **−0.23%** |
| SMA entry field | **−0.18%** |
| HTF entry field | **−0.34%** |
| State HTF4 block | **−0.47%** |
| Early-outer HTF | **−1.88%** |
| Mid HTF, all radius | **−3.37%** |
| Mid HTF, outer radius | **−2.55%** |
| Parameter 1 combined future field | **−0.42%** |
| Parameter 2 combined future field | **−0.16%** |
| Parameter 2 HTF entry field | **−0.32%** |
| Parameter 2 mid HTF, all radius | **−2.56%** |
| Parameter 2 mid HTF, outer radius | **−1.27%** |

The aggregate Parameter 2 entry objective improved and the state and early-outer
conditions passed. The strict selection gate still failed because one seed
regressed in Parameter 2 HTF entry and another seed regressed in Parameter 2 mid-time HTF,
so the per-material and seed-wise requirements were not all satisfied. The
largest mean state change was **−0.47%** in HTF4.

## Decision / 决策

The checkpoint is retained as a diagnostic branch and is not promoted. Adding
the Parameter 2 entry objective reduced the mean entry error and preserved the
aggregate mid-time improvement, but the seed-wise gate remains sensitive to
the material-specific entry path. The default protected-state/composite
reference remains unchanged, and the historical test cohort was not opened.

## Reproducibility and boundaries / 可复核性与边界

- [Screen summary](../evidence/local_studies/hro_htf_mid_recas_entry_protected_20261129_r1/summary.json)
- [Screen protocol](../evidence/local_studies/hro_htf_mid_recas_entry_protected_20261129_r1/protocol.json)
- [Runner](../examples/hro_htf_mid_recas_entry_protected_screen.py)
- Six branch checkpoints replayed exactly and all scores were recomputed.
- The result is an existing-data internal diagnostic. It does not establish
  unseen-material transfer, independent-grid behavior, experimental or FE
  validation, long-horizon physical accuracy or energy closure.

---

# Parameter 2 入口保护中段 HTF 筛选

该续训保持中段 HTF 投影强度 **0.05**，保留早段外侧 HTF 保护，并新增归一化时间零点的
全径向 Parameter 2 HTF 入口保护目标。控制分支和候选分支在三种子上使用相同的归档检查点、优化器
状态、随机状态、采样序列和每分支 120 次更新。筛选只使用现有拟合与验证数据，没有物理求解器调用。

## 内部验证

正变化表示退步，数值为相对于匹配续训控制分支的三种子均值。

| 指标 | 变化 |
|---|---:|
| 综合未来场 | **−0.23%** |
| SMA 入口场 | **−0.18%** |
| HTF 入口场 | **−0.34%** |
| HTF4 状态块 | **−0.47%** |
| 早段外侧 HTF | **−1.88%** |
| 中段 HTF 全径向 | **−3.37%** |
| 中段 HTF 外侧 | **−2.55%** |
| Parameter 1 综合未来场 | **−0.42%** |
| Parameter 2 综合未来场 | **−0.16%** |
| Parameter 2 HTF 入口场 | **−0.32%** |
| Parameter 2 中段 HTF 全径向 | **−2.56%** |
| Parameter 2 中段 HTF 外侧 | **−1.27%** |

Parameter 2 入口目标的整体误差有所改善，状态和早段外侧条件通过。严格选择门禁仍未通过，因为一个种子的
Parameter 2 HTF 入口退步，另一个种子的 Parameter 2 中段 HTF 退步，材料和逐种子条件没有全部满足。最大状态
块均值变化为 HTF4 的 **−0.47%**。

## 决策

该检查点保留为诊断分支，不晋级。加入 Parameter 2 入口目标后，入口均值误差下降，中段 HTF 的整体改善
得到保留，但逐种子门禁仍受材料特定入口路径影响。默认的受保护状态/复合参考保持不变，没有打开
历史测试工况。

## 可复核性与边界

- [筛选汇总](../evidence/local_studies/hro_htf_mid_recas_entry_protected_20261129_r1/summary.json)
- [筛选协议](../evidence/local_studies/hro_htf_mid_recas_entry_protected_20261129_r1/protocol.json)
- [运行脚本](../examples/hro_htf_mid_recas_entry_protected_screen.py)
- 六个分支检查点均通过精确回放，所有分数均已重新计算。
- 本结果属于现有数据内部诊断，不能替代未见材料迁移、独立网格、实验或 FE 验证、长时
  物理精度或能量闭合证据。
