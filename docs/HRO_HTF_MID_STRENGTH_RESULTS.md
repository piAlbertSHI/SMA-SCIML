# Stronger mid-time HTF continuation screen / 更强中段 HTF 续训筛选

This fixed-budget continuation tested whether increasing the protected
mid-time HTF projection strength from **0.02** to **0.05** produces a useful
dose-response. The control and candidate started from the same
`composite_projection_010` checkpoint, optimizer state, random state and
sampling sequence for each of three seeds. The auxiliary target was the
`Cycle 2 · Cooling stage` HTF field over normalized time **0.20–0.60** and the full radial domain.
The screen used six existing fitting cases, two internal validation cases,
120 updates per branch and zero physical-solver calls.

## Internal validation / 内部验证

Positive changes are regressions. Values are three-seed means relative to the
matched continuation control.

| Metric | Control | Strength 0.05 | Change |
|---|---:|---:|---:|
| Combined future field | 0.751209 K | 0.750524 K | −0.09% |
| SMA entry field | 0.628872 K | 0.628524 K | −0.06% |
| HTF entry field | 0.220320 K | 0.220044 K | −0.13% |
| State HTF4 block | 0.162163 K | 0.162659 K | +0.31% |
| Early-outer HTF | 1.756653 K | 1.773782 K | +0.98% |
| Mid HTF, all radius | 0.272789 K | 0.245726 K | **−9.92%** |
| Mid HTF, outer radius | 0.398359 K | 0.351709 K | **−11.71%** |
| Parameter 1 combined future field | 0.569584 K | 0.568083 K | −0.26% |
| Parameter 2 combined future field | 0.895612 K | 0.895345 K | −0.03% |

The stronger branch stayed within the five-percent state limit and improved
the aggregate mid-time window. It failed the strict candidate gate because
the seed-level Parameter 1/Parameter 2 future-field comparisons, per-material entry checks,
mid-window checks and early-outer checks were not all non-regressive. The
failure is concentrated in small boundary changes rather than a state blow-up.
The largest state-block change was **+0.31%** in HTF4.

## Decision / 决策

The strength-0.05 continuation is retained as a diagnostic checkpoint and is
not promoted. The dose-response is clear. Increasing the mid-time objective
from 0.02 to 0.05 improved the mid-window metric from a **−4.67%** change in
the earlier screen to **−9.92%**, while the early-outer metric changed from
**+0.49%** to **+0.98%**. This confirms that the target window can be improved
locally, but the current protected gradient rule does not produce a candidate
that satisfies all boundary and seed-wise gates.

The default protected-state/composite reference remains unchanged. A future
selection protocol should retain the mid-window gate and add an explicit
boundary-protection mechanism before testing higher strengths. The present
result does not justify opening the historical test cohort or changing the
public-facing default.

## Reproducibility and boundaries / 可复核性与边界

- [Screen summary](../evidence/local_studies/hro_htf_mid_strength_005_20261128_r1/summary.json)
- [Screen protocol](../evidence/local_studies/hro_htf_mid_strength_005_20261128_r1/protocol.json)
- [Runner](../examples/hro_htf_mid_strength_screen.py)
- Three-seed branch replay passed for all six checkpoints.
- The continuation reused archived checkpoints and existing data. No physical
  solver call was made.
- The result is an internal existing-data diagnostic. It is not evidence of
  unseen-material transfer, independent-grid behavior, experimental or FE
  validation, long-horizon physical accuracy or energy closure.

---

# 更强中段 HTF 续训筛选

固定预算续训检验将受保护的中段 HTF 投影强度从 **0.02** 提高到 **0.05**
是否能形成有用的剂量响应。控制分支和候选分支在三种子上分别从同一个
`composite_projection_010` 检查点、优化器状态、随机状态和采样序列开始。辅助目标为
`Cycle 2 · Cooling stage` 的 HTF 场，归一化时间为 **0.20–0.60**，覆盖全部径向位置。实验使用现有六个
拟合工况、两个内部验证工况，每个分支追加 120 次更新，物理求解器调用为 0。

## 内部验证

正变化表示退步，数值为相对于匹配续训控制分支的三种子均值。

| 指标 | 控制分支 | 强度 0.05 | 变化 |
|---|---:|---:|---:|
| 综合未来场 | 0.751209 K | 0.750524 K | −0.09% |
| SMA 入口场 | 0.628872 K | 0.628524 K | −0.06% |
| HTF 入口场 | 0.220320 K | 0.220044 K | −0.13% |
| HTF4 状态块 | 0.162163 K | 0.162659 K | +0.31% |
| 早段外侧 HTF | 1.756653 K | 1.773782 K | +0.98% |
| 中段 HTF 全径向 | 0.272789 K | 0.245726 K | **−9.92%** |
| 中段 HTF 外侧 | 0.398359 K | 0.351709 K | **−11.71%** |
| Parameter 1 综合未来场 | 0.569584 K | 0.568083 K | −0.26% |
| Parameter 2 综合未来场 | 0.895612 K | 0.895345 K | −0.03% |

强度 0.05 分支满足五个百分点的状态限制，并改善了整体中段窗口。但它没有通过严格候选
门禁，因为逐种子 Parameter 1/Parameter 2 未来场、逐材料入口、中段窗口和早段外侧指标没有全部保持
不退步。退步主要集中在小幅边界变化，而不是状态发散。最大状态块变化为 HTF4 的
**+0.31%**。

## 决策

强度 0.05 的续训检查点保留为诊断分支，不晋级。剂量响应是明确的。中段目标从 0.02 提高
到 0.05 后，中段窗口变化由前一轮的 **−4.67%** 改善到 **−9.92%**，但早段外侧指标由
**+0.49%** 变为 **+0.98%**。这说明当前受保护梯度规则能够局部改善目标窗口，却还不能同时
满足全部边界和逐种子门禁。

默认的受保护状态/复合参考模型保持不变。本地后续筛选应在测试更高强度之前加入显式边界保护
机制，并继续保留中段门禁。本结果不支持打开历史测试工况，也不支持改变对外默认模型。

## 可复核性与边界

- [筛选汇总](../evidence/local_studies/hro_htf_mid_strength_005_20261128_r1/summary.json)
- [筛选协议](../evidence/local_studies/hro_htf_mid_strength_005_20261128_r1/protocol.json)
- [运行脚本](../examples/hro_htf_mid_strength_screen.py)
- 六个检查点均通过三种子分支精确回放。
- 固定预算续训复用了归档检查点和现有数据，没有新增物理求解器调用。
- 本结果属于现有数据内部诊断，不能替代未见材料迁移、独立网格、实验或 FE 验证、长时物理
  精度或能量闭合证据。
