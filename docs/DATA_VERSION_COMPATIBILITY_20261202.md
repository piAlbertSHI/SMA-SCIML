# Cross-Version Data Compatibility Audit / 跨版本数据兼容性审计

## Scope / 范围

This read-only audit checks whether overlapping cases from `v1.1-paper220` and `v12-learning-existing63-20260910` can be pooled for model training or evaluation. It verifies archived dataset manifests, all overlapping case specifications and request hashes, implementation fingerprints, field coordinates, and the previously recorded paired-field results. No MATLAB or physical solver was run.

本次只读审计判断 `v1.1-paper220` 与 `v12-learning-existing63-20260910` 中的重叠工况能否合并用于训练或评估。审计核验归档清单、重叠工况输入和请求哈希、实现指纹、场坐标，以及既有逐对场结果。未运行 MATLAB 或物理求解器。

## Findings / 结果

The historical archive has 229 cases and the current archive has 63. They share 57 case IDs: 52 Parameter 1 and 5 Parameter 2. All 57 have identical registered inputs and request case specifications. All 114 request sidecars match their recorded hashes; the recorded configuration hash, solver compatibility commit, and constitutive parameter values also agree case by case.

旧归档有 229 个工况，当前归档有 63 个工况，两者共享 57 个工况 ID：Parameter 1 有 52 个，Parameter 2 有 5 个。57 例的登记输入和请求工况规格完全相同；114 份请求侧车的哈希均与索引记录相符。逐例核验还确认两版记录的配置哈希、求解器兼容提交号和本构材料参数一致。

The quality gates divide the overlap into **54 cases accepted in both archives** (49 Parameter 1, 5 Parameter 2) and **3 cases rejected by the historical archive but accepted by the current archive** (all Parameter 1). The three disputed cases stay outside the primary paired aggregate. They are retained as diagnostics in the machine-readable audit.

质量门将重叠工况分为两组：**54 例在两版中均通过**（Parameter 1 为 49 例，Parameter 2 为 5 例）；**3 例旧版判为无效、当前版判为有效**（均为 Parameter 1）。这 3 例不计入主要逐对统计，只保留为机器可读审计中的单独诊断记录。

For the 54 accepted pairs, stage 1 loading fields are elementwise identical. Differences first appear in the exchange stage and propagate into unloading and the later cooldown stage. Mean future space-time RMS differences across the 54 pairs are:

54 个有效配对中，第 1 阶段加载场逐元素完全相同。差异从换热阶段开始，随后传播到卸载阶段和后续冷却阶段。54 对工况的平均后续时空 RMS 差异如下：

| Stage / 阶段 | Field / 场 | Mean future RMS difference / 平均后续 RMS 差异 |
|---|---|---:|
| Stage 1 loading / 加载 | All audited fields / 所有核验场 | 0 exactly / 完全为 0 |
| Heat-rejection stage hold exchange / 保压换热 | SMA temperature / SMA 温度 | 0.0234 K |
| Heat-rejection stage hold exchange / 保压换热 | Internal fluid temperature / 管内流体温度 | 0.0462 K |
| Stage 3 unloading / 卸载 | SMA temperature / SMA 温度 | 0.0227 K |
| Stage 3 unloading / 卸载 | Deflection / 挠度 | 0.00490 mm |
| Cooling stage cooldown exchange / 冷却换热 | SMA temperature / SMA 温度 | 0.1275 K |
| Cooling stage cooldown exchange / 冷却换热 | Internal fluid temperature / 管内流体温度 | 0.2132 K |

The accepted pairs are unevenly distributed between the Parameter groups (49 versus 5), so group-specific values should be read with their sample counts. The cooling stage mean future RMS temperature difference is 0.1155 K for Parameter 1 (**n = 49**) and 0.2455 K for Parameter 2 (**n = 5**) on the SMA field; for the internal fluid field it is 0.1942 K and 0.3986 K, respectively. These small samples are descriptive and are not evidence of a calibrated material effect.

有效配对在两个 Parameter 组之间分布不均（49 对比 5），分组数值应结合样本量解读。第 4 阶段 SMA 温度场的平均后续 RMS 差异：Parameter 1（**n = 49**）为 0.1155 K，Parameter 2（**n = 5**）为 0.2455 K；管内流体温度场分别为 0.1942 K 和 0.3986 K。小样本分组仅作描述，不能据此认定材料效应已被校准。

These are archive-to-archive field discrepancies, not model prediction errors. Cycle-level labels also differ: the paired difference RMSE is 0.207 J for cooling energy and 0.0451 for COP, while loading work is unchanged. The metrics summarize solver-version sensitivity; they do not establish which version is more physically accurate.

这些是两版归档之间的场差异，不是模型预测误差。循环标量标签也存在差异：制冷量差值 RMSE 为 0.207 J，COP 差值 RMSE 为 0.0451，而加载功保持不变。这些指标说明结果对求解器版本敏感，不能单独证明哪一版更接近真实物理过程。

Selected archived energy terms show the same pattern. For cooling stage, the mean SMA-to-fluid heat term changes by +0.00669 J (pair-difference RMSE 0.207 J); the recorded system energy residual changes by −0.0436 J on average (difference RMSE 0.0734 J). The sampled signed mass transfer changes by −2.1×10⁻⁵ kg on average, and sampled hydraulic work by −5.67×10⁻⁴ J. These are comparisons of archived outputs; they do not replace an independent energy-boundary audit or establish new energy closure.

选取的归档能量项也呈现相同模式。第 4 阶段 SMA 到流体的热量项平均变化为 +0.00669 J（配对差值 RMSE 为 0.207 J）；记录的系统能量残差平均变化为 −0.0436 J（差值 RMSE 为 0.0734 J）。采样有符号质量传递平均变化为 −2.1×10⁻⁵ kg，采样液压功平均变化为 −5.67×10⁻⁴ J。这些是归档输出对照，不能替代独立的能量边界审计，也不能证明新的能量闭合结论。

## Why the outputs differ / 差异来源

The paired request sidecars record unchanged material parameter values, `GlobalXi_TimeStep_Core.m` fingerprints, and Simulink model fingerprints across the two archived runs. However, the broader physics and export-pipeline fingerprints differ. The recorded requests show changes to the exchange driver, exchange hook, and exchange-parameter builder, along with new pipe-pressure and consistency-initialization helpers. The exchange controls now enable target-duty pressure control, allow more pressure-control attempts, use explicit startup ramps and state-based initialization, and apply tighter Simulink tolerances plus load-step refinement.

配对运行请求侧车记录两版的材料参数、`GlobalXi_TimeStep_Core.m` 指纹和 Simulink 模型指纹保持一致，但更广义的物理实现与导出流水线指纹不同。请求记录显示，换热驱动器、换热接口和换热参数构建器发生了变化，并增加了管路初始压力与一致性初始化模块。新版启用了目标负荷压力控制、增加压力控制尝试次数、采用明确的启动斜坡和基于状态的一致性初始化，并收紧 Simulink 容差、增加加载步长细化。

The hash-verified request sidecars record these settings for the archived runs: target-duty flush-pressure control changed from disabled to enabled with up to four trials; both exchange stages gained a 0.02 s startup ramp and 0.01 closed-valve opening; pipe pressure is initialized from tank pressure; state-based consistency initialization is enabled with strict warning/error rejection; ODE tolerances changed from relative/absolute 10⁻²/10⁻³ to 10⁻³/10⁻⁴ and the maximum step from 0.05 s to 0.005 s; loading refinement is enabled at 960–30,720 steps. The historical source snapshot matches its archived fingerprints. At audit time, two files in the mutable current solver workspace (`GlobalXi_TimeStep_Core.m` and `Run_GlobalXi_Simulink_Cycles.m`) do not match the current archive fingerprints. Their expected and observed hashes are recorded in the machine-readable audit. The live workspace is not treated as the exact source snapshot used for the archived runs.

哈希核验通过的运行请求侧车记录了归档运行所用的这些设置：目标流量压力控制由关闭改为开启，最多尝试 4 次；两个换热阶段均增加 0.02 s 启动斜坡和 0.01 的关阀开度；管内初压由储罐压力初始化；启用基于状态的一致性初始化并严格拒绝警告或错误；ODE 相对/绝对容差由 10⁻²/10⁻³ 收紧为 10⁻³/10⁻⁴，最大步长由 0.05 s 降至 0.005 s；加载阶段细化开启，候选步数为 960–30,720。历史源码快照与其归档指纹一致。审计时，当前可变求解器工作区中的 `GlobalXi_TimeStep_Core.m` 和 `Run_GlobalXi_Simulink_Cycles.m` 两个文件与当前数据归档指纹不符。机器可读审计记录了两者的预期哈希与实测哈希。实时工作区不作为归档运行所用的精确源码快照。

The stage pattern points to the revised exchange and initialization path as the likely source of the divergence: loading remains exact, exchange fields change first, then mechanical and thermal states differ downstream. Because several settings changed together, this archive comparison cannot isolate the causal contribution of any single change. The original MAT run artifacts are unavailable locally; this conclusion uses the manifest-verified HDF5 archives and hash-verified request sidecars.

差异的阶段分布表明，换热与初始化路径的调整很可能是结果分叉的主要来源：加载阶段完全一致，换热场先变化，之后下游力学和热状态出现差异。由于多项设置同时改变，这组归档对照无法单独识别任一设置的因果贡献。原始 MAT 运行产物目前不在本地；上述结论来自清单哈希核验通过的 HDF5 归档和请求侧车。

## Data-use decision / 数据使用决定

Do not combine the overlapping rows from these two archives in one training or evaluation split. They represent repeated condition IDs with different exchange-stage targets, and pooling them would duplicate conditions while giving the model conflicting labels. Use the current 63-case archive as the primary cohort. Keep the 54 historical valid cases as a separately identified solver-version sensitivity cohort; do not describe them as independent confirmatory data because these pairs have already been analyzed. Keep the three historical failures excluded from accepted-pair metrics.

不要将两版中重叠的工况放进同一个训练集或评估划分。它们是相同工况 ID，却有不同的换热阶段标签；直接合并会重复计入工况，并给模型相互冲突的监督信号。以当前 63 例作为主数据集，54 例历史有效工况单独作为求解器版本敏感性队列；由于这些配对已经分析过，不应将其称为独立确认集。3 个历史无效工况继续排除在有效配对统计之外。

## Reproduction and evidence / 复现与证据

Run the compatibility audit from the repository root with:

```powershell
python -m examples.audit_dataset_version_compatibility
```

The audit replays **1,404 field-level metrics** from the 54 accepted pairs and matches the archived pair records. It also reports results by Parameter group and recomputes paired performance and exported energy summaries from the pair-level records. Its machine-readable results are in [audit.json](../evidence/local_studies/cross_version_compatibility_20261202_r2/audit.json). The earlier [R1 audit output](../evidence/local_studies/cross_version_compatibility_20261202_r1/audit.json) is preserved as historical evidence; it predates the current-workspace hash reconciliation and is superseded by R2. The detailed pair table and aggregate summary remain available as [pairs.json](../evidence/local_studies/solver_version_pairs_20261121/pairs.json) and [summary.json](../evidence/local_studies/solver_version_pairs_20261121/summary.json).

从仓库根目录运行以下命令可复现兼容性审计。审计重新回放 54 对有效工况的 **1,404 项场级指标**，并与归档逐对记录相符；同时按 Parameter 分组汇总，并从逐对记录重新计算性能和导出能量指标。机器可读结果见 [audit.json](../evidence/local_studies/cross_version_compatibility_20261202_r2/audit.json)。较早的 [R1 输出](../evidence/local_studies/cross_version_compatibility_20261202_r1/audit.json)作为历史证据保留；它早于当前工作区指纹核对修正，现由 R2 取代。既有逐对数据与汇总仍保存在 [pairs.json](../evidence/local_studies/solver_version_pairs_20261121/pairs.json) 和 [summary.json](../evidence/local_studies/solver_version_pairs_20261121/summary.json)。
