# HRO early-outer HTF refinement result

This study tests a narrowly localized HTF objective for the third-cycle
entrance error.  It starts from the saved `composite_projection_010` checkpoint
for each of the three seeds and appends 120 AdamW updates at the registered
learning rate.  The auxiliary loss is protected against both the base joint
loss and the time-zero entry-field loss.

The training proxy is the last supervised exchange field, `c2s4`, restricted
to HTF, normalized time `1/49..0.20`, and normalized radius `0.80..1.00`. This
is a proxy for the observed `c3s4` entrance/early field error; `c3s4` is not
used for candidate selection. The six branches use only the existing six fit
cases and two internal validation cases. No physical solver call was made.

## Internal screen

| Branch | Early-outer HTF validation | Change vs source | Max state-block change | Gate |
|---|---:|---:|---:|---|
| Composite source checkpoint | 1.9752 K | reference | 0.00% | reference |
| Projection 0.05 | 1.4251 K | **−27.85%** | +4.86% | **pass** |
| Projection 0.10 | 1.3134 K | −33.50% | +5.67% | reject |

The 0.05 branch is the selected internal continuation. It also preserves the
registered entry and material-field gates and improves the localized metric for
all three seeds. The 0.10 branch is rejected because its maximum state-block
regression exceeds the 5% limit, even though its localized field error is
lower. The source checkpoint is a per-seed reference rather than a same-budget
zero-auxiliary control, so continuation and auxiliary effects are confounded.

## Historical three-cycle replay

After selection, the source and selected checkpoints were replayed on the four
historical test cases, including the two fixed three-cycle cases. This replay
does not change selection.

| Fixed c3s4 HTF metric | Composite source | Selected 0.05 | Change |
|---|---:|---:|---:|
| Future field RMSE | 0.8723 K | 0.8935 K | **+2.43%** |
| Entry field RMSE | 0.8779 K | 0.9081 K | **+3.44%** |
| Early outer window RMSE | 1.7384 K | 1.3404 K | **−22.89%** |

The result is therefore local rather than global: the targeted early outer
region improves, but the full `c3s4` HTF future and entry errors regress. The
selected checkpoint is retained as a diagnostic research branch and is **not**
promoted to the default model. A follow-up should protect the c3s4 full-field
and entry behavior while retaining the localized objective, or add a matched
same-budget continuation control before attributing the effect to the
auxiliary term.

## Reproducibility and boundaries

- Screen protocol and six-branch evidence:
  `evidence/local_studies/hro_htf_early_outer_screen_20261128_r1/`
- Post-selection replay evidence:
  `evidence/local_studies/hro_htf_early_outer_postselection_20261128_r1/`
- Screen runner:
  `examples/hro_htf_early_outer_screen.py`
- Post-selection runner:
  `examples/audit_hro_htf_early_outer_postselection.py`
- Both `--verify-only` commands passed with exact checkpoint replays.
- Fresh physical solver calls: **0**.
- The historical replay is not unseen-material, independent-grid, experimental,
  FE, or energy-closure validation.

# HRO 早段外侧 HTF 优化结果

本轮针对第三循环入口误差开展局部 HTF 目标筛选。每个种子均从已保存的
`composite_projection_010` 检查点开始，按登记学习率追加 120 次 AdamW 更新。
辅助梯度同时受到联合损失和 time-zero 入口场损失保护。

训练代理只使用最后一个有监督换热场 `c2s4`，限定为 HTF、归一化时间
`1/49..0.20` 和归一化半径 `0.80..1.00`。它是历史 `c3s4` 入口/早段误差的
训练代理，候选选择没有使用 `c3s4`。六个分支只使用现有六个拟合工况和两个
内部验证工况，没有调用物理求解器。

内部筛选中，强度 0.05 将目标区域验证误差从 1.9752 K 降到 1.4251 K，下降
27.85%，最大状态块变化为 +4.86%，通过门禁。强度 0.10 虽将局部误差下降
33.50%，但状态块最大退步 5.67%，超过 5% 门限而拒绝。获选 0.05 分支在三
种子上均保持局部目标不退步，并保住入口和材料场门禁。

后选择历史三循环回放显示，固定 `c3s4` HTF future RMSE 从 0.8723 K 增至
0.8935 K（+2.43%），入口 RMSE 从 0.8779 K 增至 0.9081 K（+3.44%），但
早段外侧窗口从 1.7384 K 降至 1.3404 K（−22.89%）。因此这是局部有效、
整体退步的诊断分支，不能升级为默认模型。后续需要保护完整 `c3s4` 场和
入口行为，或补充同预算普通续训对照后再归因。
