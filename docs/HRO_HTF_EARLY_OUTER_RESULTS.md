# HRO early-outer HTF refinement result

This study tests a narrowly localized HTF objective for the third-cycle
entrance error.  It starts from the saved `composite_projection_010` checkpoint
for each of the three seeds and appends 120 AdamW updates at the registered
learning rate.  The auxiliary loss is protected against both the base joint
loss and the time-zero entry-field loss.

The training proxy is the last supervised exchange field, `Cycle 2 · Cooling stage`, restricted
to HTF, normalized time `1/49..0.20`, and normalized radius `0.80..1.00`. This
is a proxy for the observed `Cycle 3 · Cooling stage` entrance/early field error; `Cycle 3 · Cooling stage` is not
used for candidate selection. The six branches use only the existing six fit
cases and two internal validation cases. No physical solver call was made.

## Internal screen

| Branch | Early-outer HTF validation | Change vs source | Max state-block change | Gate |
|---|---:|---:|---:|---|
| Composite source checkpoint | 1.9752 K | reference | 0.00% | reference |
| Projection 0.05 | 1.4251 K | **−27.85%** | +4.86% | **pass** |
| Projection 0.10 | 1.3134 K | −33.50% | +5.67% | reject |

The 0.05 branch is the selected internal continuation. It passes the registered
aggregate entry and combined material-field gates and improves the localized
metric for all three seeds. However, the later material-stratified audit finds
that Cycle 2 · Cooling stage HTF entry RMSE changes by **−10.9%** for Parameter 1 and **+10.7%** for Parameter 2;
the aggregate entry gate therefore does not guarantee per-material entry
non-regression. The 0.10 branch is rejected because its maximum state-block
regression exceeds the 5% limit, even though its localized field error is
lower. The source checkpoint is a per-seed reference rather than a same-budget
zero-auxiliary control, so continuation and auxiliary effects are confounded.

## Historical three-cycle replay

After selection, the source and selected checkpoints were replayed on the four
historical test cases, including the two fixed three-cycle cases. This replay
does not change selection.

| Fixed Cycle 3 · Cooling stage HTF metric | Composite source | Selected 0.05 | Change |
|---|---:|---:|---:|
| Future field RMSE | 0.8723 K | 0.8935 K | **+2.43%** |
| Entry field RMSE | 0.8779 K | 0.9081 K | **+3.44%** |
| Early outer window RMSE | 1.7384 K | 1.3404 K | **−22.89%** |

The result is therefore local rather than global: the targeted early outer
region improves, but the full `Cycle 3 · Cooling stage` HTF future and entry errors regress. The
selected checkpoint is retained as a diagnostic research branch and is **not**
promoted to the default model. A follow-up needs an explicit mid-time HTF gate
and a matched same-budget continuation control; the original full-future scalar
gate is too coarse to detect the time-local regression found below.

## Temporal and radial trade-off audit

A separate read-only audit resolves the aggregate result by time and radius.
The table reports relative RMSE change versus the composite source, averaged
over the three seeds for each fixed case. Positive values are regressions.

| Cohort / material | Entry, all radii | Early, outer | Mid, all radii | Mid, outer | Future, all radii |
|---|---:|---:|---:|---:|---:|
| Internal `Cycle 2 · Cooling stage`, Parameter 1 | −10.9% | −21.5% | +35.7% | +85.0% | −7.6% |
| Internal `Cycle 2 · Cooling stage`, Parameter 2 | +10.7% | −30.2% | +38.7% | +83.0% | −10.7% |
| Historical `Cycle 3 · Cooling stage`, Parameter 1 | +2.5% | −14.2% | +26.4% | +41.3% | +7.0% |
| Historical `Cycle 3 · Cooling stage`, Parameter 2 | +3.7% | −25.2% | +22.1% | +41.2% | +0.9% |

The internal `Cycle 2 · Cooling stage` mid-time full-radius error rises in all six material-by-seed
comparisons even though its full-future RMSE improves for both validation cases.
The historical `Cycle 3 · Cooling stage` mid-time error also rises in all six comparisons, while
the early-outer window improves in all six. This supports a time-local
trade-off and a train-to-third-cycle profile mismatch; it does not establish a
causal role for hidden memory or prove that the auxiliary objective alone
caused the change. The seed repetitions reuse the same two cases and are not
independent-case confidence intervals.

Parameter differencing shows the largest relative update norms in the stage
transition maps (**2.65–2.95%**) and memory projection (**1.55–2.05%**), followed
by the decoder (**1.06–1.20%**). These are localization clues only, not a causal
attribution. The historical `Cycle 3 · Cooling stage` metrics were already opened in the prior
post-selection replay and are descriptive only; the next selection must use
the internal validation split and add per-material entry and mid-time guards.

## Reproducibility and boundaries

- Screen protocol and six-branch evidence:
  `evidence/local_studies/hro_htf_early_outer_screen_20261128_r1/`
- Post-selection replay evidence:
  `evidence/local_studies/hro_htf_early_outer_postselection_20261128_r1/`
- Time/radius trade-off audit and exact replay:
  `evidence/local_studies/hro_htf_early_outer_tradeoff_20261128_r1/`
- Screen runner:
  `examples/hro_htf_early_outer_screen.py`
- Post-selection runner:
  `examples/audit_hro_htf_early_outer_postselection.py`
- Both `--verify-only` commands passed with exact checkpoint replays.
- Fresh physical solver calls: **0**.
- The historical replay is not unseen-material, independent-grid, experimental,
  FE, or energy-closure validation.

# HRO 早段外侧 HTF 优化结果

该实验针对第三循环入口误差开展局部 HTF 目标筛选。每个种子均从已保存的
`composite_projection_010` 检查点开始，按登记学习率追加 120 次 AdamW 更新。
辅助梯度同时受到联合损失和 time-zero 入口场损失保护。

训练代理只使用最后一个有监督换热场 `Cycle 2 · Cooling stage`，限定为 HTF、归一化时间
`1/49..0.20` 和归一化半径 `0.80..1.00`。它是历史 `Cycle 3 · Cooling stage` 入口/早段误差的
训练代理，候选选择没有使用 `Cycle 3 · Cooling stage`。六个分支只使用现有六个拟合工况和两个
内部验证工况，没有调用物理求解器。

内部筛选中，强度 0.05 将目标区域验证误差从 1.9752 K 降到 1.4251 K，下降
27.85%，最大状态块变化为 +4.86%，通过门禁。强度 0.10 虽将局部误差下降
33.50%，但状态块最大退步 5.67%，超过 5% 门限而拒绝。获选 0.05 分支在三
种子上均保持局部目标不退步，并通过原先登记的整体入口与合并材料场门禁。
但后续材料分层审计发现，`Cycle 2 · Cooling stage` HTF 入口 RMSE 在 Parameter 1 下降 **10.9%**、在
Parameter 2 上升 **10.7%**；因此整体入口门禁不能保证逐材料入口均不退步。

后选择历史三循环回放显示，固定 `Cycle 3 · Cooling stage` HTF future RMSE 从 0.8723 K 增至
0.8935 K（+2.43%），入口 RMSE 从 0.8779 K 增至 0.9081 K（+3.44%），但
早段外侧窗口从 1.7384 K 降至 1.3404 K（−22.89%）。因此这是局部有效、
整体退步的诊断分支，不能升级为默认模型。后续需要加入显式中段 HTF 门禁，
并与同预算普通续训对照；原有全 future 单一指标过粗，未能发现时间局部退步。

## 时间—径向取舍审计

只读审计进一步按时间和半径分解误差。下表是每个固定工况跨三个种子的
RMSE 相对复合来源检查点变化；正值表示退步。

| 数据组 / 材料 | 入口全半径 | 早段外侧 | 中段全半径 | 中段外侧 | Future 全半径 |
|---|---:|---:|---:|---:|---:|
| 内部验证 `Cycle 2 · Cooling stage`，Parameter 1 | −10.9% | −21.5% | +35.7% | +85.0% | −7.6% |
| 内部验证 `Cycle 2 · Cooling stage`，Parameter 2 | +10.7% | −30.2% | +38.7% | +83.0% | −10.7% |
| 历史 `Cycle 3 · Cooling stage`，Parameter 1 | +2.5% | −14.2% | +26.4% | +41.3% | +7.0% |
| 历史 `Cycle 3 · Cooling stage`，Parameter 2 | +3.7% | −25.2% | +22.1% | +41.2% | +0.9% |

内部验证 `Cycle 2 · Cooling stage` 的中段全半径误差在 6 个材料—种子组合中全部上升，尽管
两个验证工况的全 future RMSE 都下降。历史 `Cycle 3 · Cooling stage` 中段误差也在 6 个组合中
全部上升，而早段外侧窗口在 6 个组合中全部改善。这支持“时间局部取舍及
向第三循环迁移不一致”的判断，但不能证明隐藏记忆的因果作用，也不能证明
只有辅助损失导致此变化。三种子复用同一工况，不构成独立工况置信区间。

参数差分中相对更新范数最大的是阶段转移映射（**2.65–2.95%**）和记忆投影
（**1.55–2.05%**），其次为解码器（**1.06–1.20%**）。这些仅是定位线索，不能
作因果归因。历史 `Cycle 3 · Cooling stage` 指标已在先前后选择回放中打开，此处只作描述；后续
候选选择必须使用内部验证集，并增加逐材料入口和中段逐窗门禁。机器可复核记录与精确重放
见 `evidence/local_studies/hro_htf_early_outer_tradeoff_20261128_r1/`。
