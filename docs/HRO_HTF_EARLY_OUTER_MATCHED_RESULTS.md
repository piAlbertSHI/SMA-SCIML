# Matched-control HTF continuation result

This screen was designed to separate the effect of the early-outer HTF
auxiliary objective from ordinary continuation.  It used the same
`composite_projection_010` source checkpoint, optimizer state, NumPy/PyTorch
RNG state, six fitting cases, learning rate, query budget, and 120-update
budget for both branches at each of three seeds.  A provenance audit confirmed
exact equality of all 120 `train_case_ids`, `time_indices`, and
`position_indices` sequences for every seed.  No physical solver call was made
and no historical test case was opened.

## Registered branches and gates

| Branch | Strength | Role |
|---|---:|---|
| `matched_continuation_control` | 0.00 | ordinary matched continuation |
| `matched_early_outer_htf_projection_005` | 0.05 | protected `Cycle 2 · Cooling stage` HTF auxiliary objective, time `1/49..0.20`, radius `0.80..1.00` |

The candidate had to satisfy all of the following on the two internal
validation cases, seed by seed: state-block regression no greater than 5%,
Parameter 1/Parameter 2 SMA and HTF entry non-regression, Parameter 1/Parameter 2 future-field
non-regression, mid-time HTF non-regression for both all-radius and outer-radius
windows, and early-outer HTF non-regression. The candidate was not promoted by
the runner.

## Internal validation result

Relative RMSE change is candidate versus the matched control; positive values
are regressions.

| Scope | Entry SMA | Entry HTF | Early outer HTF | Mid HTF, all radius | Mid HTF, outer radius | Future combined field |
|---|---:|---:|---:|---:|---:|---:|
| All validation cases | −6.56% | **+12.14%** | **−18.87%** | **+53.60%** | **+77.03%** | Parameter 1 **+0.35%**, Parameter 2 **+0.26%** |
| Parameter 1 | −7.28% | **+3.71%** | −14.87% | **+49.77%** | **+83.10%** | +0.35% |
| Parameter 2 | −6.42% | **+12.40%** | −20.49% | **+54.91%** | **+76.68%** | +0.26% |

The state-block mean maximum change was +4.72%, but the per-seed state gate
failed because the HTF2 block reached −5.74% (improvement is safe) and the HTF4
block reached **+10.62%** in one seed. More importantly, the candidate failed
the per-material entry gate, the mid-time HTF gate, and the per-material future
field gate. The early-outer objective improved in all three seeds, but this
gain was not sufficient to offset the systematic mid-time regression.

## Decision and boundary

`matched_early_outer_htf_projection_005` is **rejected** as a continuation
candidate. The result confirms that the apparent early-outer improvement is a
localized trade-off, not a safe global refinement. Because the matched control
was used, the conclusion no longer depends on attributing ordinary continuation
to the auxiliary objective. The two historical three-cycle cases were not used
for selection; the prior historical replay remains descriptive evidence only.

Machine-readable evidence and exact replay:

`evidence/local_studies/hro_htf_early_outer_matched_20261128_r6/`

Runner:

`examples/hro_htf_early_outer_matched_screen.py`

Verification passed with six checkpoint replays, zero fresh solver calls, zero
fresh training calls during recovery, and no candidate promotion. The original
failed aggregation bundles (`r1`–`r4`) are retained locally as diagnostic
evidence; large checkpoint files are intentionally kept outside the Git commit.

---

# 带匹配对照的 HTF 续训结果

该筛选用于区分早段外侧 HTF 辅助目标与普通续训的影响。三个种子下，两条分支
均从同一个 `composite_projection_010` 检查点、优化器状态、NumPy/PyTorch
随机状态出发，使用相同的六个拟合工况、学习率、查询预算和 120 次更新。来源
审计逐种子确认 120 次更新的 `train_case_ids`、`time_indices`、
`position_indices` 完全一致。全程 0 次物理求解，也没有打开历史测试工况。

## 分支与门禁

| 分支 | 强度 | 作用 |
|---|---:|---|
| `matched_continuation_control` | 0.00 | 匹配的普通续训对照 |
| `matched_early_outer_htf_projection_005` | 0.05 | `Cycle 2 · Cooling stage` HTF 辅助目标，时间 `1/49..0.20`、半径 `0.80..1.00`，受保护梯度更新 |

候选必须在两个内部验证工况上逐种子满足：状态块退步不超过 5%；Parameter 1 和
Parameter 2 的 SMA/HTF 入口不退步；Parameter 1/Parameter 2 future 场不退步；中段 HTF 的全半径
和外侧半径均不退步；早段外侧 HTF 不退步。runner 不自动晋级候选。

## 内部验证结果

以下为候选相对匹配普通续训的 RMSE 变化；正值表示退步。

| 范围 | 入口 SMA | 入口 HTF | 早段外侧 HTF | 中段 HTF 全半径 | 中段 HTF 外侧 | Future 合并场 |
|---|---:|---:|---:|---:|---:|---:|
| 全部验证工况 | −6.56% | **+12.14%** | **−18.87%** | **+53.60%** | **+77.03%** | Parameter 1 **+0.35%**、Parameter 2 **+0.26%** |
| Parameter 1 | −7.28% | **+3.71%** | −14.87% | **+49.77%** | **+83.10%** | +0.35% |
| Parameter 2 | −6.42% | **+12.40%** | −20.49% | **+54.91%** | **+76.68%** | +0.26% |

状态块平均最大变化为 +4.72%，但逐种子状态门禁失败：一个种子的 HTF4 状态块
退步达到 **+10.62%**。更重要的是，候选同时未通过逐材料入口门禁、中段 HTF
门禁和逐材料 future 场门禁。早段外侧目标在三个种子上均改善，但无法抵消系统性
中段退步。

## 决策与边界

`matched_early_outer_htf_projection_005` **拒绝**作为续训候选。匹配对照表明，
早段外侧改善是局部取舍，而不是安全的全局优化；该结论不依赖把普通续训误判为
辅助目标的效果。两个历史三循环工况没有参与选择，之前的历史回放仍只能作为描述性
证据。

机器可读证据与精确回放：

`evidence/local_studies/hro_htf_early_outer_matched_20261128_r6/`

运行器：

`examples/hro_htf_early_outer_matched_screen.py`

验证通过 6 个 checkpoint 回放；恢复阶段 0 次新增训练、0 次物理求解、没有候选晋级，
也没有打开历史测试集。原始聚合失败的 `r1`–`r4` 目录作为诊断证据保留在本地；大体积
checkpoint 有意不纳入 Git 提交。
