# Boundary-protected mid-time HTF screen / 边界保护中段 HTF 筛选

This continuation kept the stronger mid-time HTF projection strength at
**0.05** and added an explicit protected objective for the `Cycle 2 · Cooling stage` HTF field in
normalized time **1/49–0.20** and radius **0.80–1.00**. The control and
candidate used the same archived checkpoints, optimizer states, random states,
sampling sequence, three seeds and 120-update budget. The screen used only the
existing fit and validation data and made zero physical-solver calls.

## Internal validation / 内部验证

Positive changes are regressions. Values are three-seed means relative to the
matched continuation control.

| Metric | Control | Boundary-protected candidate | Change |
|---|---:|---:|---:|
| Combined future field | 0.751209 K | 0.749555 K | **−0.22%** |
| SMA entry field | 0.628872 K | 0.628210 K | **−0.11%** |
| HTF entry field | 0.220320 K | 0.220864 K | +0.25% |
| State HTF4 block | 0.162163 K | 0.164971 K | +1.73% |
| Early-outer HTF | 1.756653 K | 1.721481 K | **−2.00%** |
| Mid HTF, all radius | 0.272789 K | 0.261726 K | **−4.06%** |
| Mid HTF, outer radius | 0.398359 K | 0.384858 K | **−3.39%** |
| Parameter 1 combined future field | 0.569584 K | 0.566866 K | **−0.48%** |
| Parameter 2 combined future field | 0.895612 K | 0.894468 K | **−0.13%** |

The explicit early-outer protection worked at the aggregate and seed-wise
gate. The candidate still failed the strict selection gate because Parameter 2 HTF
entry increased **3.36%** on average, Parameter 2 outer-mid error increased for two
seeds, and the material and mid-window seed-wise conditions were not all
non-regressive. The maximum mean state-block change was **+1.73%** in HTF4,
below the five-percent state limit.

## Decision / 决策

The checkpoint is retained as a diagnostic branch and is not promoted. Adding
the early-outer objective to the protected set prevented the previous
boundary regression while retaining most of the mid-time improvement. The
remaining failure is material-specific and is concentrated in the Parameter 2 HTF
entry path. A follow-up should protect the Parameter 2 HTF entry objective directly
before testing another mid-time update. The default protected-state/composite
reference remains unchanged, and the historical test cohort was not opened.

## Reproducibility and boundaries / 可复核性与边界

- [Screen summary](../evidence/local_studies/hro_htf_mid_boundary_protected_20261128_r1/summary.json)
- [Screen protocol](../evidence/local_studies/hro_htf_mid_boundary_protected_20261128_r1/protocol.json)
- [Runner](../examples/hro_htf_mid_boundary_protected_screen.py)
- The six branch checkpoints replayed exactly.
- The result is an existing-data internal diagnostic. It does not establish
  unseen-material transfer, independent-grid behavior, experimental or FE
  validation, long-horizon physical accuracy or energy closure.

---

# 边界保护中段 HTF 筛选

该续训保持中段 HTF 投影强度 **0.05**，并把 `Cycle 2 · Cooling stage` HTF 在归一化时间
**1/49–0.20**、半径 **0.80–1.00** 的目标加入受保护梯度集合。控制分支和候选分支在
三种子上使用相同的归档检查点、优化器状态、随机状态、采样序列和每分支 120 次更新。
筛选只使用现有拟合与验证数据，没有物理求解器调用。

## 内部验证

正变化表示退步，数值为相对于匹配续训控制分支的三种子均值。

| 指标 | 控制分支 | 边界保护候选 | 变化 |
|---|---:|---:|---:|
| 综合未来场 | 0.751209 K | 0.749555 K | **−0.22%** |
| SMA 入口场 | 0.628872 K | 0.628210 K | **−0.11%** |
| HTF 入口场 | 0.220320 K | 0.220864 K | +0.25% |
| HTF4 状态块 | 0.162163 K | 0.164971 K | +1.73% |
| 早段外侧 HTF | 1.756653 K | 1.721481 K | **−2.00%** |
| 中段 HTF 全径向 | 0.272789 K | 0.261726 K | **−4.06%** |
| 中段 HTF 外侧 | 0.398359 K | 0.384858 K | **−3.39%** |
| Parameter 1 综合未来场 | 0.569584 K | 0.566866 K | **−0.48%** |
| Parameter 2 综合未来场 | 0.895612 K | 0.894468 K | **−0.13%** |

显式早段外侧保护在整体和逐种子门禁上均有效。候选仍未通过严格选择门禁，因为 Parameter 2 的
HTF 入口均值增加 **3.36%**，两个种子的 Parameter 2 中段外侧误差增加，材料和中段逐种子条件
没有全部保持不退步。最大状态块均值变化为 HTF4 的 **+1.73%**，仍低于五个百分点的
状态限制。

## 决策

该检查点保留为诊断分支，不晋级。将早段外侧目标加入保护集合后，前一轮的边界退步得到抑制，
同时保留了大部分中段改善。剩余失败集中在材料特定的 Parameter 2 HTF 入口路径。下一轮应直接
保护 Parameter 2 HTF 入口目标，再决定是否继续中段更新。默认的受保护状态/复合参考保持不变，
没有打开历史测试工况。

## 可复核性与边界

- [筛选汇总](../evidence/local_studies/hro_htf_mid_boundary_protected_20261128_r1/summary.json)
- [筛选协议](../evidence/local_studies/hro_htf_mid_boundary_protected_20261128_r1/protocol.json)
- [运行脚本](../examples/hro_htf_mid_boundary_protected_screen.py)
- 六个分支检查点均通过精确回放。
- 本结果属于现有数据内部诊断，不能替代未见材料迁移、独立网格、实验或 FE 验证、长时
  物理精度或能量闭合证据。
