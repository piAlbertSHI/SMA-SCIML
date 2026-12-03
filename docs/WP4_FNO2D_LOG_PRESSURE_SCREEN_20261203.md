# WP4 FNO2D pressure-coordinate sensitivity screen / WP4 FNO2D 压力坐标敏感性筛查

**Review date / 审查日期: 2026-12-03**

## English

### Question and protocol

The preceding one-seed screen suggested that replacing the raw pressure input with
`ln(pressure / 1 MPa)` was not a reliable improvement. This follow-up froze the
same training-role cohort and case-grouped folds, then repeated the paired
comparison over three seeds:

- 37 training conditions, six folds, three seeds, 150 updates per fit;
- 18 fits and 2,700 updates in total, with an estimated 138.97 CPU minutes;
- raw pressure and log-pressure models used the same fold assignments and saved
  checkpoint replay path;
- calibration and test field arrays were not read, and fresh physical-solver
  calls were zero.

This is a same-cohort sensitivity screen. It is not independent validation and
cannot promote the input transform or FNO2D as the project default.

### Pooled paired result

The table reports the mean across the three seeds. A negative paired change means
that the log-pressure input had a lower RMSE in this screen.

| Metric | Raw pressure (K) | Log pressure (K) | Paired change (K) | Relative change |
|---|---:|---:|---:|---:|
| Full field | 0.684 | 0.680 | −0.005 | −0.57% |
| SMA field | 0.725 | 0.722 | −0.003 | −0.21% |
| HTF field | 0.640 | 0.634 | −0.006 | −0.88% |

The small pooled gains are not stable across initialization. The full-field
relative changes for seeds 20261121, 20261122 and 20261123 were **+1.39%**,
**−0.33%** and **−2.76%**. SMA changes were **+2.71%**, **+0.32%** and
**−3.67%**. This spread is larger than the pooled mean and prevents a robust
claim for the transform.

### Parameter-group and case interpretation

The pooled Parameter 1 and Parameter 2 changes were both slightly negative, but
the case-level pattern was mixed. The Parameter 2 case with fingerprint
`10329572` worsened by **10.09%** in full-field RMSE, **10.96%** in SMA and
**7.29%** in HTF. The previously localized high-pressure case `4c365b25`
improved on average by **1.21%** in full field, **0.68%** in SMA and **1.98%**
in HTF, but its seed-level changes were not uniformly favorable. The result
therefore does not establish pressure as the causal source of the original
FNO2D error gap.

### Verification repair and decision

The completed run initially failed its final aggregate check because integer seed
keys in memory became string keys when written as JSON. The pre-repair failure is
preserved in `verification_failure_pre_repair.json`. The audit wrapper now
normalizes those keys before comparison; the protocol records the post-training
repair and the prior/current coordinator hashes. No checkpoint or prediction
artifact was regenerated.

The repaired verify-only audit passed with:

- 18 verified checkpoint replays and three verified seeds;
- maximum replay difference **0 K**;
- exact entry gate error **0 K**;
- matching artifact hashes;
- zero fresh training calls and zero fresh solver calls.

The log-pressure coordinate remains an exploratory sensitivity result. FNO2D is
not promoted. The next evidence-efficient step is to test input-support-aware
sampling or a frozen compatible-case holdout before authorizing another
multi-hour fit.

### Evidence and replay

- [Protocol](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/protocol.json)
- [Multiseed summary](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/summary.json)
- [Verification](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/verification.json)
- [Pre-repair failure record](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/verification_failure_pre_repair.json)
- [Runner](../examples/confirm_fno2d_log_pressure_multiseed.py)

Replay the saved evidence without fitting:

```powershell
python -m examples.confirm_fno2d_log_pressure_multiseed `
  --verify-only `
  --output evidence/local_studies/fno2d_log_pressure_screen_20261202_r2
```

## 中文

### 问题与协议

前一轮单种子筛查显示，把原始压力输入替换为
`ln(pressure / 1 MPa)` 并没有稳定收益。本轮在完全相同的训练角色数据和
工况分组折上使用三个种子重复配对比较：

- 37 个训练工况、6 折、3 个种子、每次拟合 150 次更新；
- 共 18 次拟合、2,700 次更新，预计 CPU 时间 138.97 分钟；
- 原始压力与对数压力使用相同折分和检查点回放路径；
- 未读取校准和测试场数组，新增物理求解器调用为 0。

这是同一训练队列上的敏感性筛查，不是独立验证，也不能据此晋级压力变换
或将 FNO2D 设为默认模型。

### 合并配对结果

下表为三个种子的均值。配对变化为负表示本轮对数压力的 RMSE 较低。

| 指标 | 原始压力 (K) | 对数压力 (K) | 配对变化 (K) | 相对变化 |
|---|---:|---:|---:|---:|
| 全场 | 0.684 | 0.680 | −0.005 | −0.57% |
| SMA 场 | 0.725 | 0.722 | −0.003 | −0.21% |
| HTF 场 | 0.640 | 0.634 | −0.006 | −0.88% |

合并后的微小改善并不具有初始化稳定性。三个种子在全场上的相对变化分别为
**+1.39%**、**−0.33%** 和 **−2.76%**；SMA 分别为 **+2.71%**、
**+0.32%** 和 **−3.67%**。这种波动大于合并均值，因此不能形成稳定的
变换有效性结论。

### 参数组与工况解释

Parameter 1 和 Parameter 2 的合并变化都略为负，但逐工况结果混合。指纹为
`10329572` 的 Parameter 2 工况，全场、SMA 和 HTF 分别退步 **10.09%**、
**10.96%** 和 **7.29%**。此前定位的高压力工况 `4c365b25` 平均改善了
全场 **1.21%**、SMA **0.68%** 和 HTF **1.98%**，但其逐种子变化并不
一致。因此，本轮不能证明压力是原始 FNO2D 误差差距的因果来源。

### 验证修复与结论

本轮完成后，最终合并审计第一次失败，原因是内存中的整数种子键写入 JSON
后变成字符串键，导致回读比较不一致。修复前的失败已保存到
`verification_failure_pre_repair.json`。当前审计包装器在比较前统一种子键，
协议中记录了训练完成后的修复、修复前后的协调脚本哈希。没有重新生成任何
检查点或预测文件。

修复后的只读核验通过：

- 18 个检查点回放、3 个种子均通过；
- 最大回放差值 **0 K**；
- 入口门控最大误差 **0 K**；
- 文件哈希一致；
- 新训练调用为 0，物理求解器调用为 0。

对数压力仍只作为探索性敏感性结果保留，FNO2D 不晋级。下一步应优先使用
输入支持范围感知的采样或冻结兼容工况留出进行低成本验证，再决定是否批准
新的多小时拟合。

### 证据与回放

- [协议](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/protocol.json)
- [多种子摘要](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/summary.json)
- [核验记录](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/verification.json)
- [修复前失败记录](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r2/verification_failure_pre_repair.json)
- [运行脚本](../examples/confirm_fno2d_log_pressure_multiseed.py)

不重新拟合，只回放已有证据：

```powershell
python -m examples.confirm_fno2d_log_pressure_multiseed `
  --verify-only `
  --output evidence/local_studies/fno2d_log_pressure_screen_20261202_r2
```
