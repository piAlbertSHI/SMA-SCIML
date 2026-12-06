# Parameter 2-entry protection weight screen / Parameter 2 入口保护权重筛选

This screen repeated the matched mid-time HTF continuation with the same
0.05 projection strength and early-outer protection used by the preceding
Parameter 2-entry diagnostic. The Parameter 2 HTF entry protected objective weight was
increased from **1.0** to **2.0**. All checkpoints, optimizer states, random
states, sampling sequences, seeds and update counts remained matched. The
screen used existing data and made zero physical-solver calls.

## Result / 结果

The candidate remained outside the strict gate. Relative to its matched
control, the three-seed means were **−0.23%** for combined future field error,
**−0.34%** for HTF entry error, **−1.88%** for early-outer HTF and **−3.37%**
for mid-time HTF. HTF4 state error changed by **−0.47%**. One seed still
regressed in Parameter 2 HTF entry and another in Parameter 2 mid-time HTF, so the
per-material and seed-wise requirements remained open.

The weight-2 candidate and the weight-1 candidate matched to floating-point
roundoff in every reported validation block. The active-set projection uses
protected gradient directions as half-space constraints, so positive rescaling
of one protected gradient does not change the projected direction in this
configuration.

## Decision / 决策

The weight-2 branch is retained as a negative diagnostic and is not promoted.
Increasing the protected-objective weight alone is not an effective next step.
Future changes should alter the sampled objective or continuation schedule
rather than repeat this scalar weight adjustment.

## Reproducibility and boundaries / 可复核性与边界

- [Screen summary](../evidence/local_studies/hro_htf_mid_recas_entry_weight2_20261129_r1/summary.json)
- [Screen protocol](../evidence/local_studies/hro_htf_mid_recas_entry_weight2_20261129_r1/protocol.json)
- [Runner](../examples/hro_htf_mid_recas_entry_weight2_screen.py)
- Six branch checkpoints replayed exactly and all scores were recomputed.
- The result is an existing-data internal diagnostic. It does not establish
  unseen-material transfer, independent-grid behavior, experimental or FE
  validation, long-horizon physical accuracy or energy closure.

---

# Parameter 2 入口保护权重筛选

该筛选重复了前一项 Parameter 2 入口诊断的匹配中段 HTF 续训，投影强度保持 **0.05**，并保留早段
外侧保护。Parameter 2 HTF 入口保护目标的权重由 **1.0** 提高到 **2.0**。检查点、优化器状态、随机
状态、采样序列、种子和更新次数全部匹配。筛选使用现有数据，没有物理求解器调用。

## 结果

候选仍未通过严格门禁。相对于匹配控制分支，三种子均值中综合未来场误差改善 **0.23%**，HTF
入口误差改善 **0.34%**，早段外侧 HTF 改善 **1.88%**，中段 HTF 改善 **3.37%**，HTF4 状态
误差改善 **0.47%**。一个种子的 Parameter 2 HTF 入口、另一个种子的 Parameter 2 中段 HTF 仍有退步，
材料和逐种子条件继续开放。

权重 2.0 候选与权重 1.0 候选在所有报告验证块上仅存在浮点舍入级差异。当前主动集投影把受保护
梯度方向作为半空间约束，因此在这个配置下，正比例缩放单个受保护梯度不会改变投影方向。

## 决策

权重 2.0 分支保留为负面诊断，不晋级。单纯提高保护目标权重不是有效的下一步，后续变化应调整
采样目标或续训日程，避免重复同类标量权重筛选。

## 可复核性与边界

- [筛选汇总](../evidence/local_studies/hro_htf_mid_recas_entry_weight2_20261129_r1/summary.json)
- [筛选协议](../evidence/local_studies/hro_htf_mid_recas_entry_weight2_20261129_r1/protocol.json)
- [运行脚本](../examples/hro_htf_mid_recas_entry_weight2_screen.py)
- 六个分支检查点均通过精确回放，所有分数均已重新计算。
- 本结果属于现有数据内部诊断，不能替代未见材料迁移、独立网格、实验或 FE 验证、长时
  物理精度或能量闭合证据。
