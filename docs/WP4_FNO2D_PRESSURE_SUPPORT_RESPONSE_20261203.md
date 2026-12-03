# WP4 FNO2D pressure-support response audit / WP4 FNO2D 压力支持范围响应审计

**Review date / 审查日期: 2026-12-03**

## English

### Scope

This read-only audit joins two already verified evidence bundles: the six-case
Parameter 2 static input-range audit and the three-seed raw-versus-log-pressure
screen. It uses saved JSON summaries only. No field arrays, calibration/test
labels, training calls or physical-solver calls were added.

### Findings

Only one of the six Parameter 2 cases was outside its fold-local pressure range:
fingerprint `4c365b25`, with pressure **1.642 MPa** against a fold-training range
of **0.724–1.289 MPa**. Its excess beyond the nearest boundary was **2.09**
fold-training standard deviations, and it was also the largest raw FNO2D error
case (**2.875 K**).

The saved three-seed log-pressure comparison does not show a uniform correction:

| Case fingerprint | Pressure support | Raw FNO2D field RMSE (K) | Log-pressure paired change (K) | Relative change |
|---|---|---:|---:|---:|
| `4c365b25` | outside | 2.875 | −0.041 | −1.21% |
| `10329572` | inside | 0.680 | +0.073 | +10.09% |
| `add143b8` | inside | 1.088 | −0.009 | −0.95% |
| `5ad78c01` | inside | 0.797 | +0.003 | +1.57% |
| `0ec72e6f` | inside | 0.714 | +0.025 | +3.37% |
| `363dc694` | inside | 0.669 | −0.010 | −1.52% |

The six-case Spearman coefficients are **+0.65** between pressure support excess
and raw FNO2D error, and **−0.65** between pressure support excess and the
log-pressure paired change. With one out-of-range point, these coefficients are
descriptive only. They do not establish causality or show that a log transform
will improve a new high-pressure case.

### Decision

The audit strengthens the input-support diagnosis for the original high-error
case, while showing that the log-pressure transform is not a general remedy. It
should remain a diagnostic result, not a promoted preprocessing rule. The next
low-cost comparison should use a support-aware frozen split or a compatible
Parameter 2 holdout; a new multi-hour fit is not justified by this six-case
association alone.

### Evidence and replay

- [Protocol](../evidence/local_studies/fno2d_pressure_support_response_20261203_r2/protocol.json)
- [Support-response summary](../evidence/local_studies/fno2d_pressure_support_response_20261203_r2/summary.json)
- [Verification](../evidence/local_studies/fno2d_pressure_support_response_20261203_r2/verification.json)
- [Audit script](../examples/audit_fno2d_pressure_support_response.py)

Replay the saved audit:

```powershell
python -m examples.audit_fno2d_pressure_support_response `
  --output evidence/local_studies/fno2d_pressure_support_response_20261203_r2 `
  --verify-only
```

## 中文

### 范围

本次只读审计把两个已经核验的证据包合并：6 个 Parameter 2 工况的静态
输入范围审计，以及三种子原始压力—对数压力筛查。审计只读取已经保存的
JSON 摘要，没有新增场数组、校准/测试标签、训练调用或物理求解器调用。

### 结果

6 个 Parameter 2 工况中只有一个超出其折内压力范围：指纹 `4c365b25`，压力
为 **1.642 MPa**，而该折训练范围为 **0.724–1.289 MPa**。它超过最近边界
**2.09 个**折内训练标准差，同时也是原始 FNO2D 误差最大的工况（**2.875 K**）。

已保存的三种子对数压力对照没有显示一致修正：

| 工况指纹 | 压力支持 | 原始 FNO2D 全场 RMSE (K) | 对数压力配对变化 (K) | 相对变化 |
|---|---|---:|---:|---:|
| `4c365b25` | 超出 | 2.875 | −0.041 | −1.21% |
| `10329572` | 范围内 | 0.680 | +0.073 | +10.09% |
| `add143b8` | 范围内 | 1.088 | −0.009 | −0.95% |
| `5ad78c01` | 范围内 | 0.797 | +0.003 | +1.57% |
| `0ec72e6f` | 范围内 | 0.714 | +0.025 | +3.37% |
| `363dc694` | 范围内 | 0.669 | −0.010 | −1.52% |

6 个工况的 Spearman 系数中，压力支持超出量与原始 FNO2D 误差为 **+0.65**，
与对数压力配对变化为 **−0.65**。由于只有一个超出范围点，这两个系数只能
作为描述性证据，不能证明因果关系，也不能说明对数变换一定能改善新的高压力
工况。

### 结论

本审计进一步支持原始高误差工况存在输入支持不足问题，同时表明对数压力变换
不是普适修复方法。它应继续作为诊断结果保留，不能晋级为默认预处理规则。下一步
低成本验证应采用支持范围感知的冻结划分，或选择兼容的 Parameter 2 留出工况；
仅凭这 6 个工况的关联证据，不足以批准新的多小时拟合。

### 证据与回放

- [协议](../evidence/local_studies/fno2d_pressure_support_response_20261203_r2/protocol.json)
- [支持范围响应摘要](../evidence/local_studies/fno2d_pressure_support_response_20261203_r2/summary.json)
- [核验记录](../evidence/local_studies/fno2d_pressure_support_response_20261203_r2/verification.json)
- [审计脚本](../examples/audit_fno2d_pressure_support_response.py)

回放已保存审计：

```powershell
python -m examples.audit_fno2d_pressure_support_response `
  --output evidence/local_studies/fno2d_pressure_support_response_20261203_r2 `
  --verify-only
```
