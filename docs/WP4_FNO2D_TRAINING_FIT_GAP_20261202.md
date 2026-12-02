# WP4 FNO2D training fit-gap audit / WP4 FNO2D 训练—留出误差差距审计

## English

### Scope

This read-only audit recomputed predictions from all **18 verified FNO2D checkpoints** on their own fold-training records, then replayed their saved held-out predictions. It used only the 37 conditions in the frozen training role. No model was fitted, no physical solver was called, and calibration/test field arrays remained unread.

### Aggregate fit and held-out errors

| Group | Fit training RMSE (K) | Held-out RMSE (K) | Difference (K) |
|---|---:|---:|---:|
| All conditions | 0.559 | 0.628 | +0.069 |
| Parameter 1 | 0.384 | 0.424 | +0.041 |
| Parameter 2 | 1.070 | 1.137 | +0.067 |

These are means across the 18 fold/seed fits. The training sets overlap, and the group means obscure substantial case-to-case variation: the held-out Parameter 2 fit-metric standard deviation is **0.831 K**, compared with **0.200 K** on the corresponding fold-training cases.

| Fold | Held-out Parameter 2 fingerprint | Pressure (MPa) | Parameter 2 training RMSE (K) | Held-out RMSE (K) | Difference (K) |
|---:|---|---:|---:|---:|---:|
| 1 | `363dc694` | 1.289 | 1.120 | 0.669 | −0.451 |
| 2 | `5ad78c01` | 1.167 | 1.141 | 0.797 | −0.344 |
| 3 | `add143b8` | 1.254 | 1.159 | 1.088 | −0.071 |
| 4 | `0ec72e6f` | 1.251 | 1.186 | 0.714 | −0.472 |
| 5 | `10329572` | 1.240 | 1.103 | 0.680 | −0.423 |
| 6 | `4c365b25` | 1.642 | 0.714 | 2.875 | **+2.161** |

Values are means across the three seeds. Fold 6 is the clear exception: its held-out Parameter 2 case has the previously identified pressure input above the fold-training range. Across the five Parameter 2 cases within the fold's training set, mean errors are **0.714 K** for the full field, **0.705 K** for SMA, and **0.723 K** for HTF; the held-out case scores **2.875 K**, **3.333 K**, and **2.323 K**, respectively. This pattern is consistent with an input-support problem, but the audit is descriptive and does not demonstrate pressure causality.

### Optimization progress

Across the 18 fits, the recorded normalized residual MSE fell from a mean of **0.882** over updates 1–10 to **0.0232** over updates 141–150. It also fell by a mean of **18.1%** between updates 131–140 and 141–150. The fixed 150-update fits had not reached a flat training-loss tail. More updates could reduce training loss, but this observation alone does not show that the unseen high-pressure case would improve.

### Decision

The aggregate fit-versus-held-out gap is modest; the large error is concentrated in one Parameter 2 condition whose pressure is outside its fold-training support. Extending every fit without a separately frozen validation target would not resolve that evidence gap. Keep the verified 150-update results as the current matched comparison, do not promote FNO2D, and prioritize additional compatible cases or independent validation before another architecture or update-budget selection.

All 18 checkpoint replays matched the saved OOF predictions exactly (**0 K maximum difference**), and the training and validation entry gates were exact. The fit-gap audit itself made zero training and solver calls.

### Reproducible evidence

- [Fit-gap audit protocol](../evidence/local_studies/fno2d_training_fit_gap_20261202_r1/protocol.json)
- [Fit-gap summary by fold and seed](../evidence/local_studies/fno2d_training_fit_gap_20261202_r1/summary.json)
- [Replay verification](../evidence/local_studies/fno2d_training_fit_gap_20261202_r1/verification.json)
- [Audit runner](../examples/audit_fno2d_training_fit_gap.py)

Replay the saved-checkpoint audit from the repository root:

```powershell
python -m examples.audit_fno2d_training_fit_gap --verify-only
```

## 中文

### 范围

本次只读审计使用全部 **18 个已核验的 FNO2D 检查点**，重新计算各折训练工况上的预测，并复核其已保存的留出预测。数据仅来自冻结训练角色的 37 个工况；没有新训练、没有物理求解器调用，也没有读取校准或测试场数组。

### 汇总拟合误差与留出误差

| 参数组 | 拟合训练 RMSE (K) | 留出 RMSE (K) | 差值 (K) |
|---|---:|---:|---:|
| 全部工况 | 0.559 | 0.628 | +0.069 |
| Parameter 1 | 0.384 | 0.424 | +0.041 |
| Parameter 2 | 1.070 | 1.137 | +0.067 |

以上为 18 个折—种子拟合的均值。各折训练集相互重叠，分组均值也掩盖了明显的工况差异：Parameter 2 留出误差的拟合间标准差为 **0.831 K**，对应训练折内误差标准差为 **0.200 K**。

| 折 | 留出的 Parameter 2 指纹 | 压力 (MPa) | Parameter 2 训练 RMSE (K) | 留出 RMSE (K) | 差值 (K) |
|---:|---|---:|---:|---:|---:|
| 1 | `363dc694` | 1.289 | 1.120 | 0.669 | −0.451 |
| 2 | `5ad78c01` | 1.167 | 1.141 | 0.797 | −0.344 |
| 3 | `add143b8` | 1.254 | 1.159 | 1.088 | −0.071 |
| 4 | `0ec72e6f` | 1.251 | 1.186 | 0.714 | −0.472 |
| 5 | `10329572` | 1.240 | 1.103 | 0.680 | −0.423 |
| 6 | `4c365b25` | 1.642 | 0.714 | 2.875 | **+2.161** |

表中数值为三个种子的均值。第 6 折是明显例外：其留出的 Parameter 2 工况压力超出该折训练范围。在该折的五个训练 Parameter 2 工况上，全场、SMA 和 HTF 平均误差分别为 **0.714 K**、**0.705 K** 和 **0.723 K**；留出工况相应为 **2.875 K**、**3.333 K** 和 **2.323 K**。这一模式与输入支持范围不足相符，但本审计属于描述性分析，不能证明压力具有因果作用。

### 优化进度

18 次拟合记录的归一化残差 MSE，前 10 次更新的平均值为 **0.882**，第 141–150 次更新的平均值降至 **0.0232**。从第 131–140 次更新到第 141–150 次更新，损失均值还继续下降了 **18.1%**。因此，固定 150 次更新的拟合在训练损失曲线上尚未进入平坦尾段。追加更新可能降低训练误差，但仅凭这一点不能推断此前高压力留出工况会得到改善。

### 决策

总体训练—留出差距较小；大误差集中在一个压力超出训练折支持范围的 Parameter 2 工况。若没有另行冻结的验证目标，仅延长所有拟合不能弥补证据缺口。当前保留已核验的 150 次更新对照，不晋级 FNO2D；下一步应优先寻找兼容的额外工况或独立验证，再决定是否选择新架构或更新预算。

18 个检查点的回放预测均与保存的 OOF 预测完全一致（最大差值 **0 K**），训练和验证入口门控也均精确满足。本次误差差距审计没有新训练或求解器调用。

### 可回放证据

- [训练—留出差距审计协议](../evidence/local_studies/fno2d_training_fit_gap_20261202_r1/protocol.json)
- [按折与种子整理的审计摘要](../evidence/local_studies/fno2d_training_fit_gap_20261202_r1/summary.json)
- [回放核验记录](../evidence/local_studies/fno2d_training_fit_gap_20261202_r1/verification.json)
- [审计脚本](../examples/audit_fno2d_training_fit_gap.py)

在仓库根目录回放：

```powershell
python -m examples.audit_fno2d_training_fit_gap --verify-only
```
