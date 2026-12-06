# HTF mid-time candidate localization / HTF 中段候选定位

This checkpoint-only study explains why the material-stratified HTF continuation
did not pass the seed-wise field gates. It compares the composite source,
matched continuation control, two material-stratified HTF continuations and the
same low-dose continuation with an explicit Parameter 2 mid-time protection. The
analysis uses the six fitting cases, 50 normalized time queries and 101 radial
queries. It performs autograd only and opens no validation or historical test
case.

## Gradient alignment / 梯度关系

The table reports the mean cosine over the three seeds. Positive values indicate
that the two local objective gradients point in a similar direction.

| Checkpoint | Joint vs Parameter 2 mid | Entry vs Parameter 2 mid | Future vs Parameter 2 mid | Early-outer vs Parameter 2 mid |
|---|---:|---:|---:|---:|
| Matched control | +0.037 | −0.017 | +0.472 | −0.561 |
| Mid projection 0.02, material-stratified | +0.042 | −0.025 | +0.507 | −0.479 |
| Mid projection 0.02, Parameter 2-mid protected | +0.042 | −0.025 | +0.507 | −0.479 |
| Mid projection 0.05, material-stratified | +0.049 | −0.029 | +0.552 | −0.405 |

The seed-wise future-versus-Parameter 2-mid cosines for the 0.05 continuation are
`0.833`, `0.056` and `0.767`. The seed-wise joint-versus-Parameter 2-mid cosines are
`0.081`, `0.061` and `0.004`. The limiting behavior is therefore seed-sensitive
and concentrated in the coupled operator path. The early-outer objective keeps
a strong opposing direction for the first two seeds.

## Parameter localization / 参数变化位置

Relative movement from the matched control is largest in the `transitions`
block, followed by `memory_projection` and `recurrence`.

| Continuation | transitions relative movement | memory_projection relative movement | recurrence relative movement |
|---|---:|---:|---:|
| Mid projection 0.02, material-stratified | 0.080% | 0.056% | 0.035% |
| Mid projection 0.02, Parameter 2-mid protected | 0.080% | 0.056% | 0.035% |
| Mid projection 0.05, material-stratified | 0.183% | 0.131% | 0.082% |

The explicit Parameter 2-mid protection is nearly inactive at the update level. Its
protected-gradient cosine has means `0.924`, `0.905` and `0.856` for the three
seeds, with one, zero and one negative sample respectively. The protected and
unprotected 0.02 checkpoints differ only at floating-point scale in the local
loss and gradient summaries.

## Decoder-local continuation / 解码器局部续训

The next short screen restricted the auxiliary HTF update to the `decoder`
parameter block. The base joint objective continued to update the full
operator. It used material-stratified batches, early-outer protection, Parameter 2
entry protection, three seeds and 120 updates per branch.

| Metric change versus matched control | Mean change | Seed-wise change |
|---|---:|---:|
| HTF entry | −0.69% | −0.65%, −0.86%, −0.57% |
| Early-outer HTF | −2.19% | −2.35%, −2.44%, −1.80% |
| HTF future | −0.31% | −0.27%, −0.30%, −0.36% |
| Combined future | +0.02% | −0.14%, +0.04%, +0.16% |
| HTF mid all-radius | +0.46% | +1.62%, +0.54%, −1.70% |
| HTF mid outer-radius | +1.33% | +2.25%, +6.53%, −7.11% |

The decoder-local candidate kept every state block within the five-percent
limit and preserved entry and material future-field gates. It failed the
mid-time all-radius and outer-radius seed-wise gates, so it remains a
diagnostic checkpoint and the protected-state reference remains the default.

A cooling stage transition-local screen then restricted the auxiliary update to the
`transitions.4` parameter prefix. The mean changes were **−0.16%** at HTF
entry, **+0.001%** for future HTF, **+0.05%** for all-radius mid-time HTF and
**+0.18%** for outer-radius mid-time HTF. The largest mean state change was
**+0.09%**, but seed-wise entry and material-field gates still failed. The
cooling stage transition prefix therefore has insufficient leverage for this target
under the fixed low-dose budget.

## Decision / 决策

The evidence supports a representation-level follow-up focused on the
transition and memory path. Scalar increases, additional Parameter 2-mid half-space
protection, decoder-only auxiliary updates and a cooling stage transition prefix have
all been screened under the same data split and matched budget. The next
protocol should alter the stage-specific representation or combine a bounded
readout adapter with a frozen transition path while retaining the state, entry
and material gates. No candidate from this study is promoted.

## Reproducibility and boundaries / 可复核性与边界

- [Gradient localization protocol](../evidence/local_studies/hro_htf_mid_candidate_gradient_localization_20261129_r1/protocol.json)
- [Gradient localization results](../evidence/local_studies/hro_htf_mid_candidate_gradient_localization_20261129_r1/results.json)
- [Decoder-local screen summary](../evidence/local_studies/hro_htf_mid_decoder_auxiliary_20261129_r1/summary.json)
- [Cooling stage transition-local screen summary](../evidence/local_studies/hro_htf_mid_transition4_auxiliary_20261129_r1/summary.json)
- [Decoder-local screen](../examples/hro_htf_mid_decoder_auxiliary_screen.py)
- [Cooling stage transition-local screen](../examples/hro_htf_mid_transition4_auxiliary_screen.py)
- [Auxiliary-gradient implementation](../examples/hro_gradient_surgery_screen.py)
- The localization replay covered 15 checkpoints exactly. The decoder-local and cooling stage transition-local screens each replayed six checkpoints exactly.
- All three studies used existing data, zero physical-solver calls and no candidate promotion. They leave unseen-material, independent-grid, long-horizon physical accuracy and energy closure open.

---

# HTF 中段候选定位

这项只读检查用于解释材料分层 HTF 续训为何没有通过逐种子场误差门禁。它比较复合来源、匹配控制、两种材料分层 HTF 续训，以及增加 Parameter 2 中段保护的低强度续训。分析使用 6 个拟合工况、50 个归一化时间查询点和 101 个径向查询点，只执行自动微分，没有打开验证工况或历史测试工况。

## 梯度关系

表中数值为三种子的平均余弦。正值表示两个局部目标的梯度方向相近。

| 检查点 | 联合目标与 Parameter 2 中段 | 入口与 Parameter 2 中段 | future 与 Parameter 2 中段 | 早段外侧与 Parameter 2 中段 |
|---|---:|---:|---:|---:|
| 匹配控制 | +0.037 | −0.017 | +0.472 | −0.561 |
| 中段投影 0.02，材料分层 | +0.042 | −0.025 | +0.507 | −0.479 |
| 中段投影 0.02，Parameter 2 中段保护 | +0.042 | −0.025 | +0.507 | −0.479 |
| 中段投影 0.05，材料分层 | +0.049 | −0.029 | +0.552 | −0.405 |

0.05 续训的三种子 future 与 Parameter 2 中段余弦为 `0.833`、`0.056` 和 `0.767`。联合目标与 Parameter 2 中段余弦为 `0.081`、`0.061` 和 `0.004`。限制条件具有明显的种子差异，并集中在耦合算子路径。早段外侧目标在前两个种子上仍与 Parameter 2 中段保持强反向关系。

## 参数变化位置

相对匹配控制的参数变化主要集中在 `transitions`，其次为 `memory_projection` 和 `recurrence`。

| 续训 | transitions 相对变化 | memory_projection 相对变化 | recurrence 相对变化 |
|---|---:|---:|---:|
| 中段投影 0.02，材料分层 | 0.080% | 0.056% | 0.035% |
| 中段投影 0.02，Parameter 2 中段保护 | 0.080% | 0.056% | 0.035% |
| 中段投影 0.05，材料分层 | 0.183% | 0.131% | 0.082% |

显式 Parameter 2 中段保护在逐更新层面几乎没有激活。三个种子的保护梯度余弦均值为 `0.924`、`0.905` 和 `0.856`，负样本数分别为 1、0 和 1。增加保护前后的 0.02 检查点在局部损失和梯度摘要上只出现浮点尺度差异。

## 解码器局部续训

下一项短筛选把辅助 HTF 更新限制在 `decoder` 参数块，联合目标仍更新完整算子。筛选使用材料分层批次、早段外侧保护、Parameter 2 入口保护、三种子以及每分支 120 次更新。

| 相对匹配控制的指标变化 | 平均变化 | 逐种子变化 |
|---|---:|---:|
| HTF 入口 | −0.69% | −0.65%、−0.86%、−0.57% |
| 早段外侧 HTF | −2.19% | −2.35%、−2.44%、−1.80% |
| HTF future | −0.31% | −0.27%、−0.30%、−0.36% |
| 综合 future | +0.02% | −0.14%、+0.04%、+0.16% |
| HTF 中段全径向 | +0.46% | +1.62%、+0.54%、−1.70% |
| HTF 中段外侧径向 | +1.33% | +2.25%、+6.53%、−7.11% |

解码器局部候选把所有状态块控制在百分之五门限内，并保住入口和材料 future 场门禁。它没有通过中段全径向和外侧径向的逐种子门禁，因此保留为诊断检查点，状态保护参考继续作为默认基线。

随后把辅助更新限制到 `transitions.4` 参数前缀。HTF 入口平均改善 **0.16%**，future HTF
平均变化 **+0.001%**，中段 HTF 全径向误差增加 **0.05%**，外侧径向误差增加 **0.18%**。
最大平均状态变化为 **0.09%**，但逐种子入口和材料场门禁仍失败。固定低强度预算下，
cooling stage transition 前缀对该目标的调节能力不足。

## 决策

证据支持下一项继续检查 transitions 和 memory 路径的表示级方案。标量强度增加、额外 Parameter 2 中段半空间保护、解码器局部辅助更新以及 cooling stage transition 前缀都已在相同数据划分和匹配预算下完成筛选。下一协议应改变分阶段表示，或在冻结 transition 路径的前提下加入受界定的 readout adapter，同时继续保留状态、入口和材料门禁。本研究没有候选晋级。

## 可复核性与边界

- [梯度定位协议](../evidence/local_studies/hro_htf_mid_candidate_gradient_localization_20261129_r1/protocol.json)
- [梯度定位结果](../evidence/local_studies/hro_htf_mid_candidate_gradient_localization_20261129_r1/results.json)
- [解码器局部筛选汇总](../evidence/local_studies/hro_htf_mid_decoder_auxiliary_20261129_r1/summary.json)
- [cooling stage transition 局部筛选汇总](../evidence/local_studies/hro_htf_mid_transition4_auxiliary_20261129_r1/summary.json)
- [解码器局部筛选脚本](../examples/hro_htf_mid_decoder_auxiliary_screen.py)
- [cooling stage transition 局部筛选脚本](../examples/hro_htf_mid_transition4_auxiliary_screen.py)
- [辅助梯度实现](../examples/hro_gradient_surgery_screen.py)
- 梯度定位完成 15 个检查点的精确回放，解码器局部筛选和 cooling stage transition 局部筛选各完成 6 个检查点的精确回放。
- 三项研究均使用现有数据，物理求解器调用为 0，没有候选晋级。未见材料、独立网格、长时物理精度和能量闭合仍需独立证据。
