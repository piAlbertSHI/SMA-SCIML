# Material-stratified HTF continuation screens / 材料分层 HTF 续训筛选

These screens test whether seed-wise Parameter 2 regressions came from random
mini-batch coverage. Every two-case batch contains one Parameter 1 and one Parameter 2
fitting case. The mid-time HTF objective, early-outer protection and Parameter 2
entry protection are held fixed while the projection strength is tested at
**0.05** and **0.02**. A third screen adds an explicit Parameter 2 mid-time HTF
protection at strength **0.02**. Each screen uses three seeds, 120 updates per
branch, matched continuation controls, existing data only and zero
physical-solver calls.

## Results / 结果

| Candidate | Combined future | Parameter 2 entry HTF | Parameter 2 mid HTF, all radius | Parameter 2 mid HTF, outer radius | Decision |
|---|---:|---:|---:|---:|---|
| Stratified, strength 0.05 | **+0.06%** | **−0.75%** | **−3.53%** | **−2.76%** | Rejected by seed-wise gates |
| Stratified, strength 0.02 | **+0.01%** | **−0.31%** | **−1.53%** | **−1.13%** | Rejected by seed-wise gates |
| Stratified, strength 0.02 + Parameter 2-mid protection | **+0.01%** | **−0.30%** | **−1.53%** | **−1.13%** | Rejected by seed-wise gates |

The balanced batches reduce the average Parameter 2 entry error and keep the state
change below one percent. The strict gate still fails because one Parameter 2 seed
regresses in the mid-time field. Adding the Parameter 2 mid-time protected objective
does not change the reported metrics beyond floating-point roundoff, so the
remaining failure is not fixed by adding that half-space constraint to the
current update.

## Decision / 决策

The material-stratified branches remain diagnostic checkpoints and are not
promoted. The sampling change is retained as a reusable protocol because it
removes random material omission from the continuation budget. The current
objective-projection combination is not a default-model update.

## Reproducibility and boundaries / 可复核性与边界

- [Strength 0.05 summary](../evidence/local_studies/hro_htf_mid_material_stratified_20261129_r1/summary.json)
- [Strength 0.02 summary](../evidence/local_studies/hro_htf_mid_material_stratified_light_20261129_r1/summary.json)
- [Parameter 2-mid protected summary](../evidence/local_studies/hro_htf_mid_material_stratified_recas_mid_protected_20261129_r1/summary.json)
- [Material-stratified runner](../examples/hro_htf_mid_material_stratified_screen.py)
- [Light runner](../examples/hro_htf_mid_material_stratified_light_screen.py)
- [Parameter 2-mid protected runner](../examples/hro_htf_mid_material_stratified_recas_mid_protected_screen.py)
- All three screens replayed six checkpoints exactly and opened no historical test cases.
- These are existing-data internal diagnostics. They do not establish unseen-material transfer,
  independent-grid behavior, experimental or FE validation, long-horizon physical accuracy or
  energy closure.

---

# 材料分层 HTF 续训筛选

这些筛选用于判断 Parameter 2 逐种子退步是否来自随机小批次覆盖。每个二样本批次固定包含一个 Parameter 1
和一个 Parameter 2 拟合工况。中段 HTF 目标、早段外侧保护和 Parameter 2 入口保护保持不变，投影强度测试
**0.05** 和 **0.02**。第三个筛选在强度 **0.02** 下增加显式 Parameter 2 中段 HTF 保护。每项筛选都
使用三种子、每分支 120 次更新、匹配控制、现有数据和 0 次物理求解器调用。

## 结果

| 候选 | 综合未来场 | Parameter 2 入口 HTF | Parameter 2 中段 HTF 全径向 | Parameter 2 中段 HTF 外侧 | 决策 |
|---|---:|---:|---:|---:|---|
| 分层，强度 0.05 | **+0.06%** | **−0.75%** | **−3.53%** | **−2.76%** | 逐种子门禁拒绝 |
| 分层，强度 0.02 | **+0.01%** | **−0.31%** | **−1.53%** | **−1.13%** | 逐种子门禁拒绝 |
| 分层，强度 0.02 + Parameter 2 中段保护 | **+0.01%** | **−0.30%** | **−1.53%** | **−1.13%** | 逐种子门禁拒绝 |

材料分层批次降低了 Parameter 2 入口平均误差，并把状态变化保持在一个百分点以内。严格门禁仍未通过，
因为一个 Parameter 2 种子的中段场误差退步。增加 Parameter 2 中段保护目标后，报告指标只有浮点舍入级差异，
因此剩余失败没有通过当前更新中的额外半空间约束得到修复。

## 决策

材料分层分支保留为诊断检查点，不晋级。该采样变化作为可复用协议保留，因为它消除了续训预算中
随机遗漏某一材料的问题。当前目标投影组合不改变默认模型。

## 可复核性与边界

- [强度 0.05 汇总](../evidence/local_studies/hro_htf_mid_material_stratified_20261129_r1/summary.json)
- [强度 0.02 汇总](../evidence/local_studies/hro_htf_mid_material_stratified_light_20261129_r1/summary.json)
- [Parameter 2 中段保护汇总](../evidence/local_studies/hro_htf_mid_material_stratified_recas_mid_protected_20261129_r1/summary.json)
- [材料分层脚本](../examples/hro_htf_mid_material_stratified_screen.py)
- [低强度脚本](../examples/hro_htf_mid_material_stratified_light_screen.py)
- [Parameter 2 中段保护脚本](../examples/hro_htf_mid_material_stratified_recas_mid_protected_screen.py)
- 三项筛选均通过六个检查点的精确回放，没有打开历史测试工况。
- 这些结果属于现有数据内部诊断，不能替代未见材料迁移、独立网格、实验或 FE 验证、长时
  物理精度或能量闭合证据。
