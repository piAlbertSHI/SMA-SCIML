# Cycle 2 · Cooling stage mid-time HTF proxy gradient audit

This read-only audit evaluates the proposed training proxy before any new
continuation. It uses the six fitting cases and the three saved
`composite_projection_010` checkpoints. The objective is HTF on `Cycle 2 · Cooling stage`, all
radii, normalized time `0.20–0.60`. The audit computes local gradient cosines
against the joint, entry, material, complete-future, and early-outer
objectives. No validation or historical test score is used.

## Result

| Relation | Mean cosine | Seed values | Negative seeds |
|---|---:|---:|---:|
| Fit joint vs mid HTF | 0.038 | 0.146, 0.012, −0.043 | 1/3 |
| Fit entry vs mid HTF | −0.046 | 0.052, −0.047, −0.142 | 2/3 |
| Fit field vs mid HTF | 0.040 | 0.147, 0.014, −0.041 | 1/3 |
| Mid HTF vs full future HTF | **0.680** | 0.908, 0.735, 0.397 | 0/3 |
| Early outer HTF vs mid HTF | **−0.491** | −0.858, −0.558, −0.059 | 3/3 |
| Parameter 1 mid HTF vs Parameter 2 mid HTF | 0.389 | 0.855, 0.761, −0.448 | 1/3 |

The mid-time proxy is aligned with the complete future objective for all three
seeds. Its relationship with the joint and entry objectives is weak and mixed,
which supports protecting both during continuation. The early-outer objective
is opposed to the mid-time objective for every seed, matching the observed
mid-window regression of the rejected branch.

The audit supports the registered 0.02 candidate as a bounded screen. A pass
still requires the existing per-seed state, entry, material future, mid-window,
and exact-replay gates.

## Evidence boundary

The machine-readable record is
`evidence/local_studies/hro_htf_mid_proxy_gradient_20261128_r1/`. Verification
replayed three checkpoints exactly with zero training calls, zero solver calls,
no validation scores, no historical test access, and no candidate promotion.

---

# Cycle 2 · Cooling stage 中段 HTF 代理梯度审计

本只读审计在启动新一轮续训前检查候选训练代理。数据为六个拟合工况和三个已保存的
`composite_projection_010` 检查点。目标为 `Cycle 2 · Cooling stage` 的 HTF、全半径、归一化时间
`0.20–0.60`。审计比较该目标与联合、入口、材料、完整 future 和早段外侧目标的
局部梯度余弦。没有使用验证集或历史测试分数。

## 结果

| 关系 | 平均余弦 | 三种子 | 负余弦种子数 |
|---|---:|---:|---:|
| 拟合联合目标 vs 中段 HTF | 0.038 | 0.146、0.012、−0.043 | 1/3 |
| 拟合入口目标 vs 中段 HTF | −0.046 | 0.052、−0.047、−0.142 | 2/3 |
| 拟合场目标 vs 中段 HTF | 0.040 | 0.147、0.014、−0.041 | 1/3 |
| 中段 HTF vs 完整 future HTF | **0.680** | 0.908、0.735、0.397 | 0/3 |
| 早段外侧 HTF vs 中段 HTF | **−0.491** | −0.858、−0.558、−0.059 | 3/3 |
| Parameter 1 中段 HTF vs Parameter 2 中段 HTF | 0.389 | 0.855、0.761、−0.448 | 1/3 |

中段代理与完整 future 目标在三个种子上均保持一致。它与联合和入口目标的关系较弱且
存在混合方向，因此续训时需要同时保护这两个目标。早段外侧目标与中段目标在三个种子
上均相反，与被拒分支的中段退步相符。

该审计支持把强度 0.02 候选作为受限筛选。候选仍需通过既有逐种子状态、入口、材料
future、中段窗口和精确回放门禁。

## 证据边界

机器可读记录位于
`evidence/local_studies/hro_htf_mid_proxy_gradient_20261128_r1/`。验证逐点回放三个
检查点，0 次训练、0 次物理求解、没有验证分数、没有打开历史测试集，也没有候选晋级。
