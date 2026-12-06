# WP4 FNO2D Parameter 2 input diagnostics / WP4 FNO2D Parameter 2 输入诊断

## English

### Scope

Two follow-up checks examined the largest saved out-of-fold (OOF) error from the six-fold FNO2D screen. The first audited all eight causal side-state features in the frozen 37-condition training role. The second compared raw pressure with `ln(pressure / 1 MPa)` using the same six folds, the same 150 updates per fit, and the paired seed **20261121**. Both used existing training-role data only; neither opened calibration or test fields nor called a physical solver.

These analyses were motivated by a condition selected after inspecting its OOF error. They are post-hoc diagnostics, not independent validation. The one-seed transform screen does not support model selection or promotion.

### Input-range findings

The worst-error condition (anonymized fingerprint `4c365b258e742f9abe46e83e68f7e46017d046b17c88831a2f4860757a274fb4`, fold 6) has pressure **1.642 MPa**, above its fold-training range of **0.724–1.289 MPa** and **4.21** training-fold standard deviations above the mean. The other five static controls are within that fold's training ranges.

All eight stage-specific causal side-state values for this condition are also within their fold-training ranges at both Heat-rejection stage and Cooling stage. Their largest absolute standardized value is **1.425**. This weakens the specific hypothesis that side-state range extrapolation explains this condition's large OOF error, but does not rule out interactions or other architectural and data causes.

A different Parameter 2 condition (fingerprint prefix `5ad78c01`, fold 2) has two Cooling stage side-state values outside its fold-training ranges: `cold_buffer_temp_in` and `simscape_cold_sink_pipe_T_state_in_K`, both at **3.25** fold-training standard deviations. Its three-seed FNO2D OOF full-field RMSE is **0.797 K**, far below the worst condition. Across the six Parameter 2 cases, these are the only side-state values outside a training range. This small, selected cohort cannot establish that either pressure or side-state extrapolation causes the observed errors.

### Paired log-pressure screen

The transform was applied to the pressure feature before the existing fold-local mean and population-standard-deviation scaling. All other inputs, model settings, entry-field gate, targets and fold assignments were unchanged. One paired seed was used to keep this screen to six fits.

| Metric | Raw pressure (K) | Log pressure (K) | Relative change |
|---|---:|---:|---:|
| Full field | 0.6726 | 0.6820 | +1.39% |
| SMA strip | 0.6846 | 0.7031 | +2.71% |
| HTF | 0.6604 | 0.6602 | −0.04% |

On the six Parameter 2 conditions pooled together, the matched-seed full-field RMSE increased **2.03%**, SMA increased **3.04%**, and HTF increased **0.50%**. On the high-pressure condition itself, full-field error increased from **2.683 K** to **2.727 K** and SMA error increased **3.17%**; HTF error decreased **0.875%**. The transform therefore did not repair the high-pressure case and was not retained as an improved model input.

The screen completed **6 fits × 150 updates** in **46.0 minutes**. All six saved checkpoints passed replay with maximum prediction difference **0 K**, and the exact-entry error remained **0 K**. The first post-fit verifier run exposed a parser assumption about JSON-array training histories; the verifier was corrected without changing any fitted artifact, then the independent verify-only replay passed. Calibration/test fields remained unread and solver calls were zero.

### Decision and boundary

Retain raw pressure as the current FNO2D input representation. Do not tune or promote from this post-hoc one-seed comparison. The high-pressure case is a candidate extrapolation diagnostic, not proof of causal failure; the training-role Parameter 2 sample has only six conditions. Any later model-selection claim needs a newly frozen validation cohort or other independent evidence.

### Reproducible evidence

- [Input-range audit protocol](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/protocol.json)
- [Input-range audit summary](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/summary.json)
- [Side-state range audit summary](../evidence/local_studies/fno2d_parameter2_side_state_ranges_20261202_r2/summary.json)
- [Side-state audit verification](../evidence/local_studies/fno2d_parameter2_side_state_ranges_20261202_r2/verification.json)
- [Log-pressure screen protocol](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r1/protocol.json)
- [Paired OOF results and artifact hashes](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r1/summary.json)
- [Independent checkpoint replay](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r1/verification.json)
- [Range-audit runner](../examples/audit_fno2d_parameter2_input_range.py)
- [Side-state range-audit runner](../examples/audit_fno2d_parameter2_side_state_ranges.py)
- [Log-pressure screen runner](../examples/screen_fno2d_log_pressure_transform.py)

Replay the checks from the repository root:

```powershell
python -m examples.audit_fno2d_parameter2_input_range --verify-only
python -m examples.audit_fno2d_parameter2_side_state_ranges --verify-only
python -m examples.screen_fno2d_log_pressure_transform --verify-only
```

## 中文

### 范围

本次后续核查围绕六折 FNO2D 筛查中误差最大的存档折外（OOF）工况开展。第一项检查冻结的 37 个训练工况中的八个因果侧状态特征；第二项以配对种子 **20261121**，在相同六折、每次拟合 150 次更新的条件下，对照原始压力输入与 `ln(pressure / 1 MPa)` 变换。两项工作都只使用现有训练角色数据，没有读取校准或测试场，也没有调用物理求解器。

这些分析是在查看 OOF 误差并确定问题工况后开展的，属于事后诊断，不是独立验证。单种子输入变换筛查不足以支持模型选择或晋级。

### 输入范围发现

误差最大的工况（匿名指纹 `4c365b258e742f9abe46e83e68f7e46017d046b17c88831a2f4860757a274fb4`，第 6 折）压力为 **1.642 MPa**，高于所在折训练范围 **0.724–1.289 MPa**，也高于训练折均值 **4.21 个标准差**。另外五个静态控制量均位于该折训练范围内。

该工况在 Heat-rejection stage 和 Cooling stage 的八项因果侧状态值也都位于对应训练折范围内，最大绝对标准化值为 **1.425**。这使“该工况因侧状态输入范围外推而产生大 OOF 误差”的解释缺少直接支持，但无法排除特征交互、其他架构因素或数据因素。

另一个 Parameter 2 工况（指纹前缀 `5ad78c01`，第 2 折）在 Cooling stage 有两项侧状态超出训练折范围：`cold_buffer_temp_in` 和 `simscape_cold_sink_pipe_T_state_in_K`，二者均高出训练折均值 **3.25 个标准差**。该工况三个种子合并的 FNO2D OOF 全场 RMSE 为 **0.797 K**，远低于误差最大的工况。在六个 Parameter 2 工况中，只有上述两项侧状态值超出训练范围。这个规模很小且经过事后筛选的队列，不能证明压力或侧状态外推会导致观测误差。

### 配对对数压力筛查

变换在既有折内均值与总体标准差标准化之前作用于压力特征。其他输入、模型设置、入口场门控、目标和折分均未改变。为控制计算量，本筛查使用一个配对种子，共六次拟合。

| 指标 | 原始压力 (K) | 对数压力 (K) | 相对变化 |
|---|---:|---:|---:|
| 全场 | 0.6726 | 0.6820 | +1.39% |
| SMA strip | 0.6846 | 0.7031 | +2.71% |
| HTF | 0.6604 | 0.6602 | −0.04% |

对六个 Parameter 2 工况合并统计，配对种子的全场 RMSE 上升 **2.03%**，SMA 上升 **3.04%**，HTF 上升 **0.50%**。在高压力工况本身，全场误差由 **2.683 K** 上升至 **2.727 K**，SMA 误差上升 **3.17%**；HTF 误差下降 **0.875%**。因此，该变换没有修复高压力工况，不能作为改进后的模型输入方案保留。

筛查共完成 **6 次拟合 × 每次 150 次更新**，耗时 **46.0 分钟**。六个检查点均通过回放，预测最大差值为 **0 K**，入口边界误差仍为 **0 K**。首次训练后核验因未处理 JSON 数组格式的训练历史而失败；修正核验器时未改动任何训练产物，随后独立 verify-only 回放全部通过。校准和测试场保持未读状态，物理求解器调用为零。

### 决策与结论边界

FNO2D 当前继续使用原始压力输入表示。本次事后单种子对照不用于继续调参或晋级模型。高压力工况只能作为候选输入外推诊断，不能据此证明因果失效；训练角色内的 Parameter 2 只有六个工况。若要提出模型选择或改进结论，需要重新冻结验证队列或取得其他独立证据。

### 可回放证据

- [输入范围审计协议](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/protocol.json)
- [输入范围审计摘要](../evidence/local_studies/fno2d_parameter2_input_range_20261202_r2/summary.json)
- [侧状态范围审计摘要](../evidence/local_studies/fno2d_parameter2_side_state_ranges_20261202_r1/summary.json)
- [侧状态范围审计核验记录](../evidence/local_studies/fno2d_parameter2_side_state_ranges_20261202_r1/verification.json)
- [对数压力筛查协议](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r1/protocol.json)
- [配对 OOF 结果与产物哈希](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r1/summary.json)
- [检查点独立回放记录](../evidence/local_studies/fno2d_log_pressure_screen_20261202_r1/verification.json)
- [静态输入范围审计脚本](../examples/audit_fno2d_parameter2_input_range.py)
- [侧状态范围审计脚本](../examples/audit_fno2d_parameter2_side_state_ranges.py)
- [对数压力筛查脚本](../examples/screen_fno2d_log_pressure_transform.py)

在仓库根目录回放核验：

```powershell
python -m examples.audit_fno2d_parameter2_input_range --verify-only
python -m examples.audit_fno2d_parameter2_side_state_ranges --verify-only
python -m examples.screen_fno2d_log_pressure_transform --verify-only
```
